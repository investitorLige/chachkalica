"""The console's image box labeller for dataset projects
(``fleet.services.image_labeller``): page context, one task, save, image bytes."""

import json

from django.http import FileResponse, Http404, JsonResponse
from django.urls import path

from console.api import _model_admin, api_view
from console.serialize import jsonable


def _project(request, pk):
    _model, ma = _model_admin(request, "fleet", "project")
    if ma is None:
        return None, JsonResponse({"error": "unknown resource"}, status=404)
    obj = ma.get_queryset(request).select_related("dataset", "annotator").filter(pk=pk).first()
    if obj is None:
        return ma, JsonResponse({"error": f"unknown project {pk!r}"}, status=404)
    return ma, obj


@api_view
def project_context(request, pk):
    """GET: the project, its classes and tags, and every task with its state."""
    from fleet.services import image_labeller as svc  # noqa: PLC0415

    if request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)
    ma, project = _project(request, pk)
    if isinstance(project, JsonResponse):
        return project
    try:
        classes = svc.classes(project)
        tasks = svc.list_tasks(project)
    except svc.LabelError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    return JsonResponse(jsonable({
        "pk": project.pk,
        "title": str(project),
        "dataset": {"pk": project.dataset_id, "name": project.dataset.name},
        "annotator": project.annotator.username,
        "can_change": ma.has_change_permission(request, project),
        "classes": classes,
        "tags": svc.tag_specs(project),
        "tasks": tasks,
    }))


@api_view
def project_task(request, pk, task_id):
    """GET: one task's boxes and tag answers. POST: save them to Label Studio."""
    from fleet.services import image_labeller as svc  # noqa: PLC0415

    ma, project = _project(request, pk)
    if isinstance(project, JsonResponse):
        return project
    try:
        if request.method == "POST":
            if not ma.has_change_permission(request, project):
                return JsonResponse({"error": "You may not label this project."}, status=403)
            try:
                body = json.loads(request.body or b"{}")
            except ValueError:
                return JsonResponse({"error": "Bad JSON."}, status=400)
            return JsonResponse(jsonable(svc.save(project, task_id, body)))
        if request.method != "GET":
            return JsonResponse({"error": "method not allowed"}, status=405)
        return JsonResponse(jsonable(svc.task_view(project, task_id)))
    except svc.LabelError as exc:
        return JsonResponse({"error": str(exc)}, status=400)


@api_view
def project_image(request, pk):
    """The bytes of the dataset image ``?name=``."""
    from fleet.services import image_labeller as svc  # noqa: PLC0415

    _ma, project = _project(request, pk)
    if isinstance(project, JsonResponse):
        return project
    image = svc.image_path(project, request.GET.get("name") or "")
    if image is None:
        raise Http404("no such image")
    response = FileResponse(open(image, "rb"))
    response["Cache-Control"] = "private, max-age=3600"
    return response


urlpatterns = [
    path("label/projects/<int:pk>", project_context),
    path("label/projects/<int:pk>/tasks/<int:task_id>", project_task),
    path("label/projects/<int:pk>/image", project_image),
]
