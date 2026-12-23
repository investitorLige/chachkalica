"""Dev aid: call a console API endpoint as an in-memory staff user and print the JSON.

    python manage.py console_probe /api/overview [--section ppe]

No session or user row is created: the request carries an unsaved superuser
object, which is enough for the admin's permission checks.
"""

import json

from django.contrib.auth import get_user_model
from django.contrib.messages.storage.fallback import FallbackStorage
from django.core.management.base import BaseCommand
from django.test import RequestFactory
from django.urls import resolve


class Command(BaseCommand):
    help = "Print a console API response as an in-memory staff user."

    def add_arguments(self, parser):
        parser.add_argument("path")
        parser.add_argument("--section", default="")
        parser.add_argument("--post", default=None, help="JSON body to POST")

    def handle(self, path, section, post, **opts):
        user = get_user_model()(username="console-probe", is_staff=True, is_superuser=True, is_active=True)
        rf = RequestFactory()
        headers = {"HTTP_X_SECTION": section} if section else {}
        if post is not None:
            request = rf.post(path, data=post, content_type="application/json", **headers)
        else:
            request = rf.get(path, **headers)
        request.user = user
        request.session = {}
        request._messages = FallbackStorage(request)
        request._dont_enforce_csrf_checks = True
        match = resolve(request.path_info)
        response = match.func(request, *match.args, **match.kwargs)
        try:
            self.stdout.write(json.dumps(json.loads(response.content), indent=1, default=str))
        except ValueError:
            self.stdout.write(f"{response.status_code} {response.content[:300]!r}")
