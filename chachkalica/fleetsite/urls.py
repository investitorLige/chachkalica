"""Root URL configuration for fleetsite.

- the Django admin is the operator UI (provision / setup-dataset / sync / remove)
- `django_rq` exposes the queue + failed-job dashboards under the admin
- the fleet app contributes the Label Studio webhook receiver at /hook
"""

from django.contrib import admin
from django.urls import include, path

from console.urls import api_urls as console_api_urls, app_urls as console_app_urls
from django.views.generic import RedirectView

from videos.views import ls_stream
from synthgen.mcp import endpoint as synth_mcp
from fleetsite.admin_views import (
    benchmark_console_view,
    bundle_sync_view,
    brief_view,
    class_sync_view,
    dataset_tags_view,
)

admin.site.site_header = "Chachkalica Fleet"
admin.site.site_title = "Chachkalica Fleet"
admin.site.index_title = "Label Studio annotator fleet"

urlpatterns = [
    # React console (chachkalica/frontend, built into console/static) + its JSON API.
    path("api/", include("datamachine.api")),
    path("api/", include(console_api_urls)),
    # MCP server for the Synthetic tab (bearer token, see docs/synthetic-runs.md).
    path("mcp/synth", synth_mcp),
    path("app/", include(console_app_urls)),
    # Standalone admin page (must precede admin.site.urls so it isn't shadowed);
    # admin_view enforces the same staff-only auth as the rest of the admin.
    path(
        "admin/benchmarks/",
        admin.site.admin_view(benchmark_console_view),
        name="benchmark-console",
    ),
    # JSON endpoint shared by the "Sync bundle" button on every inference form;
    # same admin_view auth, same must-precede-admin.site.urls rule as above.
    path(
        "admin/bundles/sync/",
        admin.site.admin_view(bundle_sync_view),
        name="bundle-sync",
    ),
    # Same shape, for the "Check classes" button on the dataset-eval form.
    path(
        "admin/classes/sync/",
        admin.site.admin_view(class_sync_view),
        name="class-sync",
    ),
    # The tag-availability panel both evaluate forms show; same rules as above.
    path(
        "admin/datasets/tags/",
        admin.site.admin_view(dataset_tags_view),
        name="dataset-tags",
    ),
    # Every project's own blank admin front — /admin/s/<slug>/, one row in
    # AdminSection per front, no code change or redeploy to add one — is NOT
    # routed here. SectionAdminMiddleware intercepts it earlier (swapping in
    # admin_sections.section_urlconf) before URL resolution ever sees this
    # urlconf; see that middleware's docstring for why a urlpattern with a
    # captured slug doesn't work.
    # Staff-only draft write-ups served from data/briefs/ (no rebuild to edit).
    path(
        "admin/briefs/<slug:slug>/",
        admin.site.admin_view(brief_view),
        name="brief",
    ),
    path("admin/", admin.site.urls),
    path("django-rq/", include("django_rq.urls")),
    # Login-free, token-signed clip stream for annotators' Label Studio tasks —
    # their browsers fetch it directly; see videos.services.video_labels.
    path("videos/ls/<str:token>/<str:name>", ls_stream, name="video-ls-stream"),
    path("", include("fleet.urls")),
    # The admin is the whole operator UI, so the bare host lands there.
    path("", RedirectView.as_view(url="/app/", permanent=False)),
]
