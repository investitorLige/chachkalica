"""The "Run on…" admin action, shared by every admin whose rows are GPU-pool jobs.

One intermediate page (``admin/training/run_on_node.html``): pick where — any free
GPU of the pool, this box only, or one build node — and, for training, fresh or
resume; then each selected row is queued on the pool
(``training.services.scheduler``). See ``training.services.compute`` for what a
job on a build node does.
"""

from __future__ import annotations

from django.contrib import messages
from django.contrib.admin import helpers
from django.template.response import TemplateResponse

from training.models import BuildNode
from training.services import compute


def _pin_from_value(value: str):
    """``(pin, None)`` or ``(None, error)`` for a placement form value: blank =
    any free GPU, ``local`` = this box, a pk = that build node."""
    from training.services import scheduler

    value = (value or "").strip()
    if not value or value == "auto":
        return scheduler.AUTO, None
    if value == "local":
        return scheduler.LOCAL, None
    node = BuildNode.objects.filter(pk=value if value.isdigit() else 0,
                                    status=BuildNode.ACTIVE).first()
    if node is None:
        return None, "That build node is gone or retired; nothing was queued."
    try:
        compute.require_compute(node)
    except compute.ComputeError as exc:
        return None, str(exc)
    return node, None


def run_on_node(model_admin, request, queryset, *, noun: str, enqueue, skip=None,
                modes=None):
    """Render the form, or apply it.

    ``enqueue(row, pin, mode)`` queues one row on the pool (``pin`` as
    :func:`training.services.scheduler.submit` takes it) and may raise
    ``scheduler.AlreadyRunning``. ``skip(row) -> str | None`` returns a reason to
    leave a row out. ``modes`` are ``(value, label)`` choices passed back to
    ``enqueue`` as ``mode``.
    """
    from training.services import scheduler

    nodes = list(BuildNode.objects.filter(status=BuildNode.ACTIVE))
    if request.POST.get("apply"):
        pin, error = _pin_from_value(request.POST.get("node"))
        if error:
            model_admin.message_user(request, error, level=messages.ERROR)
            return None
        mode = request.POST.get("mode") or (modes[0][0] if modes else "")
        queued = []
        for row in queryset:
            reason = skip(row) if skip else None
            if reason:
                model_admin.message_user(request, f"#{row.pk}: {reason}; skipped.",
                                         level=messages.WARNING)
                continue
            try:
                enqueue(row, pin, mode)
            except scheduler.AlreadyRunning as exc:
                model_admin.message_user(request, str(exc), level=messages.WARNING)
                continue
            queued.append(row.pk)
        if queued:
            model_admin.message_user(
                request, f"Queued on {scheduler.describe_pin(pin)}: "
                         f"{', '.join(f'#{pk}' for pk in queued)}. They start as GPUs free "
                         f"up — see Training → GPU jobs.")
        return None

    return TemplateResponse(request, "admin/training/run_on_node.html", {
        **model_admin.admin_site.each_context(request),
        "title": f"Run {noun} on…",
        "noun": noun,
        "rows": list(queryset),
        "nodes": nodes,
        "modes": modes or [],
        "sync_minutes": max(1, compute.SYNC_INTERVAL // 60),
        "action": request.POST.get("action"),
        "selected": [str(row.pk) for row in queryset],
        "action_checkbox_name": helpers.ACTION_CHECKBOX_NAME,
    })


# ── the "Run on" field of the forms that create and queue a job ──────────────
# Generate run, Fine-tune, Evaluate (Models and Datasets tabs), video Evaluate.
# Template: admin/training/_run_on.html, fed by ``run_on_context()``.


def run_on_context(pool: bool = False) -> dict:
    """``pool``: the form queues GPU-pool jobs, so its default is any free GPU."""
    return {"run_on_nodes": list(BuildNode.objects.filter(status=BuildNode.ACTIVE)),
            "run_on_pool": pool}


def pin_from_form(request):
    """``(pin, None)`` or ``(None, error)`` from a GPU-pool form's "Run on" field
    (see :func:`training.services.scheduler.submit`). Checked before the form
    creates anything, so a node that is down or build-only is refused up front."""
    return _pin_from_value(request.POST.get("run_on"))


def node_from_form(request):
    """``(node, None)``, ``(None, None)`` for this box, or ``(None, error)``.

    Checked before the form creates anything, so a node that is down or build-only
    is refused on the form instead of leaving errored rows behind.
    """
    pk = (request.POST.get("run_on") or "").strip()
    if not pk:
        return None, None
    node = BuildNode.objects.filter(pk=pk, status=BuildNode.ACTIVE).first()
    if node is None:
        return None, "That build node is gone or retired; nothing was queued."
    try:
        compute.require_compute(node)
    except compute.ComputeError as exc:
        return None, str(exc)
    return node, None
