from django.urls import include, path, re_path

from console import api, views

api_urls = [
    path("me", api.me),
    path("sections", api.create_section),
    path("nav", api.nav),
    path("overview", api.overview),
    path("r/<str:app_label>/<str:model_name>/", api.resource_list),
    path("r/<str:app_label>/<str:model_name>/action", api.resource_action),
    path("r/<str:app_label>/<str:model_name>/summary", api.resource_summary),
    path("r/<str:app_label>/<str:model_name>/pick", api.resource_pick),
    path("r/<str:app_label>/<str:model_name>/folders", api.folder_op),
    path("r/<str:app_label>/<str:model_name>/move", api.folder_move),
    path("r/<str:app_label>/<str:model_name>/<str:pk>/", api.resource_detail),
    path("training/runs/<int:pk>/live", api.training_live),
    path("tag-analytics", api.tag_analytics_context),
    path("drivers/members", api.drivers_members),
    path("datasets/<int:pk>/labels", api.dataset_labels),
    path("datasets/analytics", api.dataset_analytics),
    path("datasets/<int:pk>/duplicates", api.dataset_duplicates),
    path("videos/evals/<int:pk>/analytics", api.video_eval_analytics),
    path("", include("console.datasets_viewers")),
    path("", include("console.training_pages")),
    path("", include("console.media_pages")),
    path("", include("console.report_pages")),
    path("", include("console.eval_pages")),
    path("", include("console.eval_metrics")),
    path("", include("console.changeform")),
    path("", include("console.deletes")),
    path("", include("console.label_pages")),
    path("", include("synthgen.console_api")),
]

app_urls = [
    re_path(r"^(?P<path>.*)$", views.app),
]
