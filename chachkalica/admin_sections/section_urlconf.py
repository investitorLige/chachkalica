"""The URLconf ``SectionAdminMiddleware`` swaps in for any ``/admin/s/<slug>/``
request. ``section_site`` is mounted at this module's own root ("") — the
slug prefix has already been stripped from ``request.path_info`` by the time
Django resolves against this — so nothing here needs to know about it.
"""

import functools
import types

from django.urls import path

from admin_sections.sites import section_site
from fleetsite.admin_views import bundle_sync_view, class_sync_view

urlpatterns = [
    # A handful of ModelAdmins (videos, cameras) call reverse("bundle-sync")
    # directly rather than through admin_site.name — since they're mirrored
    # onto section_site like everything else, that name needs to resolve here
    # too. Must precede the catch-all site.urls below for the same
    # prefix-shadowing reason fleetsite/urls.py documents for the main site.
    path("bundles/sync/", section_site.admin_view(bundle_sync_view), name="bundle-sync"),
    path("classes/sync/", section_site.admin_view(class_sync_view), name="class-sync"),
    path("", section_site.urls),
]


@functools.lru_cache(maxsize=None)
def console_urlconf(slug):
    """The URLconf a console API request for project ``slug`` reverses against.

    Console API views live under ``/api/`` on the main URLconf but serve
    ``section_site``'s ModelAdmins, whose list cells build links with
    ``reverse(f"{self.admin_site.name}:…")``, i.e. ``section_admin:…``. Only
    ``/admin/s/<slug>/`` requests (via the middleware) had that namespace, so
    under the console every such cell raised NoReverseMatch and showed "—"
    (the blank dataset names in a project). This is the main URLconf plus
    ``section_site`` mounted at its real ``/admin/s/<slug>/`` path, so those
    links come out exactly as the classic section front would build them.
    """
    from importlib import import_module

    from django.conf import settings

    root = import_module(settings.ROOT_URLCONF)
    module = types.ModuleType(f"admin_sections.console_urlconf_{slug}")
    module.urlpatterns = [path(f"admin/s/{slug}/", section_site.urls), *root.urlpatterns]
    return module
