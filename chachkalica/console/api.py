"""JSON API behind the React console (``/api/...``).

Every resource endpoint goes through the ModelAdmin already registered for
that model, so search, filters, ordering, pagination, actions and section
scoping behave exactly as they do on the classic changelist. The console never
grows a second copy of that logic.

Section scoping: the client sends ``X-Section: <slug>``. The request is then
served by ``section_site``'s scoped ModelAdmins with ``admin_section_slug``
set, and the ambient section context is active, so rows created by an action
get tagged to that section like they do under ``/admin/s/<slug>/``.
"""

import functools
import json

from django.apps import apps
from django.contrib import admin, messages
from django.contrib.admin.helpers import ACTION_CHECKBOX_NAME
from django.contrib.admin.views.main import ORDER_VAR, PAGE_VAR, SEARCH_VAR
from django.http import HttpResponseRedirect, JsonResponse, QueryDict
from django.urls import get_urlconf, set_urlconf
from django.utils.text import slugify
from django.views.decorators.http import require_GET, require_POST

from admin_sections import context as section_context
from admin_sections.models import AdminSection
from admin_sections.shared import tag_shared_into
from admin_sections.section_urlconf import console_urlconf
from admin_sections.sites import section_site
from console.action_groups import with_groups
from console import overview as overview_svc
from console import registry
from console.serialize import cell, column_meta, html_to_cell, jsonable
from training.services import label_fingerprint


def api_view(fn):
    """Staff-only, section-aware, JSON errors instead of login redirects."""

    @functools.wraps(fn)
    def wrapper(request, *args, **kwargs):
        if not (request.user.is_authenticated and request.user.is_active and request.user.is_staff):
            return JsonResponse({"error": "login required", "login": "/admin/login/?next=/app/"}, status=401)
        slug = request.headers.get("X-Section") or ""
        if slug:
            if not AdminSection.objects.filter(slug=slug).exists():
                return JsonResponse({"error": f"unknown section {slug!r}"}, status=404)
            request.admin_section_slug = slug
            ctx = slug
        else:
            ctx = section_context.MAIN
        previous_urlconf = get_urlconf()
        if slug:
            set_urlconf(console_urlconf(slug))
        try:
            # Stale-label checks walk whole datasets on the data machine:
            # only when the page asks for them (the lists' "Check for stale
            # labels" button).
            with section_context.active(ctx), label_fingerprint.checking(stale_scope(request)):
                return fn(request, *args, **kwargs)
        finally:
            set_urlconf(previous_urlconf)

    return wrapper


def stale_scope(request) -> bool | frozenset:
    """``?_stale=1``: check every eval for stale labels; ``?_stale=<dataset>``
    (repeatable): only evals on those datasets; absent: none."""
    picked = [v for v in request.GET.getlist("_stale") if v]
    if "1" in picked:
        return True
    return frozenset(picked)


def _site(request):
    return section_site if getattr(request, "admin_section_slug", None) else admin.site


def classic_prefix(request):
    slug = getattr(request, "admin_section_slug", None)
    return f"/admin/s/{slug}/" if slug else "/admin/"


def _model_admin(request, app_label, model_name):
    try:
        model = apps.get_model(app_label, model_name)
    except LookupError:
        return None, None
    ma = _site(request)._registry.get(model)
    return model, ma


def _native_form(ma):
    from console.changeform import native_form  # noqa: PLC0415

    return native_form(ma)


def _drain_messages(request):
    return [{"level": m.level_tag or "info", "text": str(m.message)} for m in messages.get_messages(request)]


# ── session / nav ────────────────────────────────────────────────────────────


@require_GET
@api_view
def me(request):
    return JsonResponse({
        "username": request.user.get_username(),
        "is_superuser": request.user.is_superuser,
        "sections": [{"slug": s.slug, "name": s.name} for s in AdminSection.objects.order_by("name")],
        "section": getattr(request, "admin_section_slug", None),
        "classic": classic_prefix(request),
    })


@require_POST
@api_view
def create_section(request):
    """Make a new, empty project (an ``AdminSection``) from the console's
    project menu. Same permission as adding one on the classic admin."""
    if not request.user.has_perm("admin_sections.add_adminsection"):
        return JsonResponse({"error": "You can't create projects."}, status=403)
    try:
        body = json.loads(request.body or b"{}")
    except ValueError:
        body = {}
    name = str(body.get("name") or "").strip()
    if not name:
        return JsonResponse({"error": "Give the project a name."}, status=400)
    if len(name) > 100:
        return JsonResponse({"error": "Keep the name under 100 characters."}, status=400)
    slug = slugify(name)[:50].strip("-")
    if not slug:
        return JsonResponse({"error": "The name needs at least one letter or digit."}, status=400)
    if AdminSection.objects.filter(slug=slug).exists():
        return JsonResponse({"error": f"A project with the address “{slug}” already exists."}, status=400)
    section = AdminSection.objects.create(name=name, slug=slug)
    tag_shared_into(section)
    return JsonResponse({"slug": section.slug, "name": section.name}, status=201)


@require_GET
@api_view
def nav(request):
    return JsonResponse({"areas": registry.nav(_site(request))})


@require_GET
@api_view
def overview(request):
    return JsonResponse(overview_svc.build(request))


# ── generic resources ────────────────────────────────────────────────────────


def _changelist(request, model_admin):
    """Build the admin's own ChangeList from the console's query params.

    The console speaks the admin's query vocabulary (``q``, ``o``, ``p``,
    filter params, ``folder``) so filter choices round-trip verbatim and
    folders behave exactly as on the classic changelist: no ``folder`` is the
    root (unfiled rows; a search there covers every folder), ``folder=<id>``
    one folder, ``folder=all`` everything.
    """
    params = request.GET.copy()
    for name in CONSOLE_PARAMS:
        params.pop(name, None)
    original = request.GET
    request.GET = params
    try:
        return model_admin.get_changelist_instance(request)
    finally:
        request.GET = original


# Params the console adds on top of the admin's vocabulary; never passed to
# ChangeList, which would reject them as unknown lookups.
CONSOLE_PARAMS = ("_status", "_since", "_stale")


def _apply_status_pick(request, cl, model, ma, names):
    """Narrow the changelist to the ``_since`` window, then to rows whose
    *displayed* status is ``_status``.

    Displayed, not stored: "stale" evals are stored as "ok". Re-running
    ``get_results`` re-counts and re-paginates over the narrowed queryset.
    """
    from console import summary  # noqa: PLC0415

    since = summary.window_start(request.GET.get("_since"))
    if since is not None:
        cl.queryset = summary._in_window(cl.queryset, model, since)
    pick = request.GET.get("_status")
    if not pick:
        if since is not None:
            cl.get_results(request)
        return
    col = summary.status_column([column_meta(n, model, ma) for n in names])
    if col is None:
        return
    qs = cl.queryset
    if qs.count() <= summary.ROW_CAP:
        pks = [o.pk for o in qs[: summary.ROW_CAP] if summary.derived_status(o, ma, col) == pick]
        cl.queryset = qs.filter(pk__in=pks)
    else:
        field = col["name"] if summary._field(model, col["name"]) else "status"
        cl.queryset = qs.filter(**{field: pick})
    cl.get_results(request)


@require_GET
@api_view
def resource_summary(request, app_label, model_name):
    from console import summary  # noqa: PLC0415

    model, ma = _model_admin(request, app_label, model_name)
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    if not ma.has_view_or_change_permission(request):
        return JsonResponse({"error": "forbidden"}, status=403)
    cl = _changelist(request, ma)
    names = [n for n in cl.list_display if n != "action_checkbox"]
    since = summary.window_start(request.GET.get("_since"))
    out = summary.build(model, ma, names, cl.queryset, f"{app_label}.{model_name}", since=since)
    if hasattr(ma, "_fingerprint_source"):
        # This list can tell stale evals apart, on request only: for every
        # dataset, or for the ones whose rows asked.
        scope = stale_scope(request)
        out["stale_check"] = "on" if scope is True else "off"
        out["stale_datasets"] = [] if scope is True else sorted(scope)
    return JsonResponse(out)


def _folder_payload(cl, model_admin, request):
    from admin_folders.mixin import FolderAdmin  # noqa: PLC0415

    if not isinstance(model_admin, FolderAdmin):
        return None
    if cl.folder_nav is None:  # filled lazily by the folder changelist's get_queryset
        cl._load_folders(request)
    nav = cl.folder_nav
    return {
        "current": nav["current"].pk if nav["current"] else None,
        "showing_all": nav["showing_all"],
        "searching_all": nav["searching_all"],
        "searching_subtree": nav["searching_subtree"],
        # Breadcrumb, top level first, the open folder last.
        "path": [{"id": p["folder"].pk, "name": p["folder"].name} for p in nav["path"]],
        # Subfolders of the open folder (top-level folders at the root).
        "items": [
            {"id": f["folder"].pk, "name": f["folder"].name, "count": f["count"]}
            for f in nav["folders"]
        ],
        # Every folder, depth-first, for move pickers.
        "tree": [
            {"id": t["folder"].pk, "name": t["folder"].name, "parent": t["folder"].parent_id,
             "depth": t["depth"], "label": t["label"], "count": t["count"],
             "can_hold_current": t["can_hold_current"]}
            for t in nav["tree"]
        ],
    }


PICK_CAP = 2000


@require_GET
@api_view
def resource_pick(request, app_label, model_name):
    """Every row an action could run on, for the action row picker.

    Unlike the list, this ignores the open folder, the table's filters and
    pagination: it is the admin's own changelist with ``folder=all`` (so
    section scoping and ``get_queryset`` still apply), narrowed only by ``q``
    through the admin's search. Each row carries the folder it is filed in.
    Capped at ``PICK_CAP`` rows; ``truncated`` says to search for the rest.
    """
    model, ma = _model_admin(request, app_label, model_name)
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    if not ma.has_view_or_change_permission(request):
        return JsonResponse({"error": "forbidden"}, status=403)
    params = QueryDict(mutable=True)
    q = request.GET.get(SEARCH_VAR, "").strip()
    if q:
        params[SEARCH_VAR] = q
    params["folder"] = "all"
    original = request.GET
    request.GET = params
    try:
        cl = ma.get_changelist_instance(request)
    finally:
        request.GET = original
    qs = cl.queryset
    total = qs.count()
    objs = list(qs[:PICK_CAP])

    folder_of = {}
    folder_order = []
    try:
        from admin_folders import services as fs  # noqa: PLC0415

        folders = list(fs.folders_for(model, request))
        by_id = {f.pk: f for f in folders}
        for folder_id, object_ids in fs.filed_ids(folders).items():
            label = fs.path_label(by_id[folder_id], by_id)
            for oid in object_ids:
                folder_of[str(oid)] = label
        # Folder paths depth-first, so the picker's sections follow the tree.
        folder_order = [fs.path_label(f, by_id) for f, _ in fs.tree_order(fs.children_map(folders))]
    except Exception:  # noqa: BLE001 — folders are a nicety here, never a blocker
        folder_of, folder_order = {}, []

    return JsonResponse({
        "rows": [
            {"pk": jsonable(o.pk), "label": str(o), "folder": folder_of.get(str(o.pk))}
            for o in objs
        ],
        "folders": folder_order,
        "total": total,
        "truncated": total > len(objs),
    })


@require_GET
@api_view
def resource_list(request, app_label, model_name):
    model, ma = _model_admin(request, app_label, model_name)
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    if not ma.has_view_or_change_permission(request):
        return JsonResponse({"error": "forbidden"}, status=403)
    cl = _changelist(request, ma)
    names = [n for n in cl.list_display if n != "action_checkbox"]
    _apply_status_pick(request, cl, model, ma, names)
    cols = [column_meta(n, model, ma) for n in names]
    rows = []
    for obj in cl.result_list:
        rows.append({
            "pk": jsonable(obj.pk),
            "label": str(obj),
            "cells": {c["name"]: cell(c["name"], obj, ma, c["kind"]) for c in cols},
        })

    filters = []
    for spec in cl.filter_specs:
        choices = []
        for choice in spec.choices(cl):
            qs = choice.get("query_string", "")
            choices.append({
                "label": str(choice.get("display", "")),
                "selected": bool(choice.get("selected")),
                "query": qs.lstrip("?"),
            })
        filters.append({"title": str(spec.title), "choices": choices})

    folders = _folder_payload(cl, ma, request)
    actions = [
        {"name": name, "label": html_to_cell(desc % {
            "verbose_name_plural": model._meta.verbose_name_plural,
            "verbose_name": model._meta.verbose_name,
        } if "%(" in str(desc) else desc)["text"]}
        for name, (_func, _n, desc) in (ma.get_actions(request) or {}).items()
        # Folders are native in the console (folder bar, move menu, drag and drop).
        if name != "move_to_folder"
    ]
    actions = with_groups(ma, actions)

    for i, name in enumerate(names):
        try:
            model._meta.get_field(name)
            sortable = True
        except Exception:  # noqa: BLE001
            sortable = bool(getattr(getattr(ma, name, None), "admin_order_field", None))
        cols[i]["sortable"] = sortable
        cols[i]["order_index"] = i + 1  # the admin's ``o`` param is 1-based over list_display
    # A button the admin puts in a column header (e.g. "Re-check" over Duplicates).
    header_actions = getattr(ma, "console_column_actions", {}) or {}
    available_actions = ma.get_actions(request) or {}
    for col in cols:
        spec = header_actions.get(col["name"])
        if spec and spec.get("action") in available_actions:
            col["header_action"] = {
                "action": spec["action"],
                "label": spec.get("label", "Run"),
                "title": spec.get("title", ""),
                "all_when_none": bool(spec.get("all_when_none")),
            }

    return JsonResponse({
        "key": f"{app_label}.{model_name}",
        "verbose_name": str(model._meta.verbose_name),
        "verbose_name_plural": str(model._meta.verbose_name_plural),
        "columns": cols,
        "rows": rows,
        "count": cl.result_count,
        "total": cl.full_result_count,
        "page": cl.page_num + (0 if cl.page_num >= 1 else 1),
        "pages": cl.paginator.num_pages,
        "per_page": cl.list_per_page,
        "search_enabled": bool(ma.get_search_fields(request)),
        "filters": filters,
        "folders": folders,
        "actions": actions,
        "can_add": ma.has_add_permission(request),
        "native_form": _native_form(ma),
        "classic": f"{classic_prefix(request)}{app_label}/{model_name}/",
        "query": {
            "q": request.GET.get(SEARCH_VAR, ""),
            "o": request.GET.get(ORDER_VAR, ""),
            "p": request.GET.get(PAGE_VAR, ""),
            "folder": request.GET.get("folder", ""),
            "status": request.GET.get("_status", ""),
        },
    })


# ── folders ──────────────────────────────────────────────────────────────────


def _folder_admin(request, app_label, model_name):
    from admin_folders.mixin import FolderAdmin  # noqa: PLC0415

    model, ma = _model_admin(request, app_label, model_name)
    if ma is None:
        return None, None, JsonResponse({"error": "unknown resource"}, status=404)
    if not isinstance(ma, FolderAdmin):
        return None, None, JsonResponse({"error": "this list has no folders"}, status=400)
    # Same rule as the admin: folders never touch the rows, so view permission is enough.
    if not ma.has_view_or_change_permission(request):
        return None, None, JsonResponse({"error": "forbidden"}, status=403)
    return model, ma, None


def _body(request):
    try:
        return json.loads(request.body or b"{}")
    except ValueError:
        return None


@require_POST
@api_view
def folder_op(request, app_label, model_name):
    """Create, rename, move or delete one of this list's folders on this front.

    Mirrors ``FolderAdmin._folder_op``. ``create`` takes an optional
    ``parent`` (folder id; omitted or null = top level); ``move`` takes
    ``parent`` (folder id or "root"). Deleting a folder moves its rows and
    subfolders up one level; it never deletes rows.
    """
    from admin_folders import services as fs  # noqa: PLC0415

    model, ma, err = _folder_admin(request, app_label, model_name)
    if err:
        return err
    body = _body(request)
    if body is None:
        return JsonResponse({"error": "bad json"}, status=400)
    op = body.get("op")
    name = str(body.get("name") or "")
    raw_parent = body.get("parent")

    def parent_or_error():
        if raw_parent in (None, "", "root"):
            return None, None
        parent = fs.get_folder(model, request, raw_parent)
        if parent is None:
            return None, JsonResponse({"error": "That parent folder no longer exists."}, status=404)
        return parent, None

    try:
        if op == "create":
            parent, perr = parent_or_error()
            if perr:
                return perr
            folder, created = fs.create_folder(model, request, name, parent=parent)
            return JsonResponse({"ok": True, "folder": {"id": folder.pk, "name": folder.name}, "created": created})

        folder = fs.get_folder(model, request, body.get("folder"))
        if folder is None:
            return JsonResponse({"error": "That folder no longer exists."}, status=404)
        if op == "rename":
            fs.rename_folder(model, request, folder, name)
            return JsonResponse({"ok": True, "folder": {"id": folder.pk, "name": folder.name}})
        if op == "move":
            if raw_parent in (None, ""):
                return JsonResponse({"error": "Pick where to move the folder."}, status=400)
            parent, perr = parent_or_error()
            if perr:
                return perr
            fs.move_folder(model, request, folder, parent)
            where = f"“{parent.name}”" if parent else "the top level"
            return JsonResponse({"ok": True, "folder": {"id": folder.pk, "name": folder.name},
                                 "message": f"Moved “{folder.name}” into {where}."})
        if op == "delete":
            old = folder.name
            parent = fs.delete_folder(model, request, folder)
            where = f"“{parent.name}”" if parent else "the top level"
            return JsonResponse({
                "ok": True,
                "parent": parent.pk if parent else None,
                "message": f"Deleted folder “{old}”. Its rows and subfolders moved up to {where}.",
            })
    except fs.FolderError as e:
        return JsonResponse({"error": str(e)}, status=400)
    return JsonResponse({"error": f"unknown op {op!r}"}, status=400)


@require_POST
@api_view
def folder_move(request, app_label, model_name):
    """File rows into a folder (``folder``: id), back to the top level
    (``folder``: "root"), or into a new folder (``new_folder``: name, made
    inside ``parent`` when given)."""
    from admin_folders import services as fs  # noqa: PLC0415

    model, ma, err = _folder_admin(request, app_label, model_name)
    if err:
        return err
    body = _body(request)
    if body is None:
        return JsonResponse({"error": "bad json"}, status=400)
    ids = [str(i) for i in body.get("ids", [])]
    if not ids:
        return JsonResponse({"error": "Select at least one row."}, status=400)
    new_name = str(body.get("new_folder") or "").strip()
    if new_name:
        parent = fs.get_folder(model, request, body.get("parent")) if body.get("parent") else None
        folder, _ = fs.create_folder(model, request, new_name, parent=parent)
    elif body.get("folder") == "root":
        folder = None
    else:
        folder = fs.get_folder(model, request, body.get("folder"))
        if folder is None:
            return JsonResponse({"error": "Pick a destination folder."}, status=400)
    # Only rows this front can see; a section can't file another section's rows.
    objects = list(ma.get_queryset(request).filter(pk__in=ids))
    fs.move_to_folder(model, request, objects, folder)
    where = f"“{folder.name}”" if folder else "the top level"
    noun = model._meta.verbose_name if len(objects) == 1 else model._meta.verbose_name_plural
    return JsonResponse({
        "ok": True,
        "moved": len(objects),
        "folder": {"id": folder.pk, "name": folder.name} if folder else None,
        "message": f"Moved {len(objects)} {noun} to {where}.",
    })


def _field_rows(request, model, ma, obj):
    rows = []
    seen = set()
    try:
        fieldsets = ma.get_fieldsets(request, obj)
    except Exception:  # noqa: BLE001
        fieldsets = [(None, {"fields": [f.name for f in model._meta.concrete_fields]})]
    for title, opts in fieldsets:
        items = []
        for entry in opts.get("fields", ()):
            for name in entry if isinstance(entry, (list, tuple)) else (entry,):
                if name in seen:
                    continue
                seen.add(name)
                meta = column_meta(name, model, ma)
                items.append({**meta, "cell": cell(name, obj, ma, meta["kind"])})
        rows.append({"title": str(title) if title else None, "fields": items})
    return rows


def _inlines(request, ma, obj):
    out = []
    for inline in ma.get_inline_instances(request, obj):
        fk_model = inline.model
        try:
            qs = inline.get_queryset(request)
            from django.forms.models import _get_foreign_key  # noqa: PLC0415
            fk = _get_foreign_key(ma.model, fk_model, fk_name=getattr(inline, "fk_name", None))
            qs = qs.filter(**{fk.name: obj})[:200]
        except Exception:  # noqa: BLE001
            continue
        fields = [f for f in (inline.get_fields(request, obj) or []) if isinstance(f, str)][:10]
        cols = [column_meta(n, fk_model, inline) for n in fields]
        out.append({
            "title": str(inline.verbose_name_plural or fk_model._meta.verbose_name_plural),
            "columns": cols,
            "rows": [
                {"pk": jsonable(r.pk), "label": str(r),
                 "cells": {c["name"]: cell(c["name"], r, inline, c["kind"]) for c in cols}}
                for r in qs
            ],
        })
    return out


@require_GET
@api_view
def resource_detail(request, app_label, model_name, pk):
    model, ma = _model_admin(request, app_label, model_name)
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    obj = ma.get_queryset(request).filter(pk=pk).first()
    if obj is None:
        return JsonResponse({"error": "not found on this front"}, status=404)
    status = None
    for attr in ("status", "last_status"):
        val = getattr(obj, attr, None)
        if isinstance(val, str) and val:
            status = val
            break
    actions = [
        {"name": name, "label": html_to_cell(desc)["text"] if "%(" not in str(desc) else name.replace("_", " ")}
        for name, (_f, _n, desc) in (ma.get_actions(request) or {}).items()
    ]
    actions = with_groups(ma, actions)
    return JsonResponse({
        "key": f"{app_label}.{model_name}",
        "pk": jsonable(obj.pk),
        "label": str(obj),
        "verbose_name": str(model._meta.verbose_name),
        "status": status,
        "fieldsets": _field_rows(request, model, ma, obj),
        "inlines": _inlines(request, ma, obj),
        "actions": actions,
        "can_change": ma.has_change_permission(request, obj),
        "native_form": _native_form(ma),
        "classic": f"{classic_prefix(request)}{app_label}/{model_name}/{obj.pk}/change/",
        "classic_list": f"{classic_prefix(request)}{app_label}/{model_name}/",
    })


@require_POST
@api_view
def resource_action(request, app_label, model_name):
    """Run an admin action the way the changelist would.

    Actions that finish in one step (enqueue a job, flip a flag) return None
    or a redirect: their messages come back and the console refreshes.
    Actions with an intermediate page (pick a dataset, set export options,
    confirm a delete) render a template; its form is parsed
    (``console.forms_parse``) and returned as ``form`` for the console to draw.
    Submitting it posts ``fields`` (every name/value pair, hidden ones
    included) back here, which calls the same action function with that POST,
    exactly as the template's own form would. A multi-step action simply
    returns its next form. An intermediate page does no work until its own
    form is submitted, so nothing runs twice.
    """
    from django.template.response import TemplateResponse  # noqa: PLC0415

    from console.forms_parse import parse_action_page  # noqa: PLC0415

    model, ma = _model_admin(request, app_label, model_name)
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    try:
        body = json.loads(request.body or b"{}")
    except ValueError:
        return JsonResponse({"error": "bad json"}, status=400)
    action = body.get("action")
    ids = [str(i) for i in body.get("ids", [])]
    fields = body.get("fields")
    available = ma.get_actions(request) or {}
    if action not in available:
        return JsonResponse({"error": f"unknown action {action!r}"}, status=400)
    if not ids and body.get("all"):
        # Only a column-header action that asks for it may run on every row.
        allowed = {spec.get("action") for spec in (getattr(ma, "console_column_actions", {}) or {}).values()
                   if spec.get("all_when_none")}
        if action not in allowed:
            return JsonResponse({"error": f"{action!r} needs a selection"}, status=400)
        ids = [str(pk) for pk in ma.get_queryset(request).values_list("pk", flat=True)]
    if not ids:
        return JsonResponse({"error": "select at least one row"}, status=400)

    func = available[action][0]
    queryset = ma.get_queryset(request).filter(pk__in=ids)
    post = QueryDict(mutable=True)
    if isinstance(fields, list):
        for pair in fields:
            if isinstance(pair, (list, tuple)) and len(pair) == 2 and pair[0] not in ("csrfmiddlewaretoken",):
                post.appendlist(str(pair[0]), "" if pair[1] is None else str(pair[1]))
    # The selection and action always come from the console, never from the form.
    post["action"] = action
    post.setlist(ACTION_CHECKBOX_NAME, ids)
    post.setdefault("index", "0")
    request.POST = post
    response = func(ma, request, queryset)
    classic = f"{classic_prefix(request)}{app_label}/{model_name}/"
    if response is None:
        return JsonResponse({"ok": True, "messages": _drain_messages(request)})
    if isinstance(response, HttpResponseRedirect):
        location = response["Location"]
        if location.split("?")[0].rstrip("/").endswith(f"{app_label}/{model_name}"):
            return JsonResponse({"ok": True, "messages": _drain_messages(request)})
        return JsonResponse({"ok": True, "redirect": location, "messages": _drain_messages(request)})
    if isinstance(response, TemplateResponse):
        response.render()
        form = parse_action_page(response.content.decode("utf-8", "replace"))
        if form is not None:
            return JsonResponse({"ok": True, "form": form, "messages": _drain_messages(request)})
    # Anything else (a file, a page with no form we can read): the classic page.
    _drain_messages(request)
    return JsonResponse({
        "ok": True,
        "classic_form": {"url": classic, "action": action, "ids": ids},
    })


# ── hand-built pages ─────────────────────────────────────────────────────────


@require_GET
@api_view
def drivers_members(request):
    """The boxes (or predictions) behind a measure range on What drives errors.

    Same page query as Tag analytics (``kind``, ``eval``, ``source``, ``hide``)
    plus ``population``, ``class``, ``where`` (see ``console.drivers``),
    ``offset`` and ``errors=1``.
    """
    from django.http import Http404  # noqa: PLC0415

    from console import drivers  # noqa: PLC0415
    from eval_pipelines import admin as ep  # noqa: PLC0415

    try:
        eval_obj, _kind = ep._resolve_eval_for_tags(request)
    except Http404 as exc:
        return JsonResponse({"error": str(exc) or "unknown eval"}, status=404)
    loaded, problem = ep._load_tag_analysis(eval_obj, ep._source_filter(request),
                                            ep._scope_filter(request))
    if loaded is None:
        return JsonResponse({"error": problem}, status=400)
    table, index, _sources = ep._visible(loaded, request)
    raw_class = request.GET.get("class")
    try:
        page = drivers.members(
            table, index, request.GET.get("population") or "miss",
            None if raw_class in (None, "") else int(raw_class),
            drivers.parse_where(request.GET.get("where")),
            errors_only=request.GET.get("errors") == "1",
            offset=int(request.GET.get("offset") or 0),
        )
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    return JsonResponse(jsonable(page))


@require_GET
@api_view
def tag_analytics_context(request):
    """Everything the classic Tag analytics page renders server-side, as JSON.

    Same helpers and same order as ``CombinedEvalAdmin.tag_analytics_view``;
    the per-slice numbers keep coming from the page's own JSON endpoints
    (``tag-analytics/data/`` and friends), which the console calls directly.
    """
    from django.http import Http404  # noqa: PLC0415
    from urllib.parse import urlencode  # noqa: PLC0415

    from eval_pipelines import admin as ep  # noqa: PLC0415

    try:
        eval_obj, kind = ep._resolve_eval_for_tags(request)
    except Http404 as exc:
        return JsonResponse({"error": str(exc) or "unknown eval"}, status=404)
    source = ep._source_filter(request)
    hidden = ep._hidden_tags(request)
    loaded, problem = ep._load_tag_analysis(eval_obj, source, ep._scope_filter(request))
    iou = ep._match_iou(request.GET)
    query = ep._page_query(kind, eval_obj, source, hidden, iou, **ep._scope_kw(request))
    # ``threshold=`` scores the report's counts at another confidence; a bad
    # value falls back to the eval's own, like ``iou=``.
    try:
        threshold = float(request.GET.get("threshold") or "")
    except ValueError:
        threshold = None
    out = {
        "title": str(eval_obj),
        "dataset": eval_obj.dataset.name,
        "kind": kind,
        "fatal": problem,
        "query": urlencode(query),
        "source": source,
        "source_choices": ep._source_choices(eval_obj),
        "hidden_tags": hidden,
        "vlm_models": ep._vlm_models(),
        "reannotated": sorted(ep.label_review.reannotated_images(ep._eval_labels_dir(eval_obj))),
        "test_sets": ep.test_sets.section(eval_obj, kind),
        "is_video": kind == ep.video_tag_analysis.KIND,
        "classic": f"{classic_prefix(request)}eval_pipelines/combinedeval/tag-analytics/?{urlencode(query)}",
    }
    if loaded is not None:
        out["catalogue"] = ep._catalogue_status(loaded[1], hidden)
        table, index, sources = ep._visible(loaded, request)
        out["sources"] = sources
        out["scope"] = index.scope
        report = ep.tag_analytics.report(table, index,
                                         None if ep._scoped(request) else eval_obj.metrics,
                                         threshold)
        out["report"] = report
        curve_tags = ep.tag_curves.curve_tags(index)
        out["curve_tags"] = curve_tags
        out["bars"] = ep.tag_curves.breakdown_bars(report["breakdowns"] + report["person_breakdowns"])
        out["tag_glossary"] = ep.tag_analytics.tag_glossary(index)
    return JsonResponse(jsonable(out))


@require_GET
@api_view
def training_live(request, pk):
    # A run lives on Runs or on Fine-tuning runs (the trainingrun admin excludes fine-tunes).
    run = ma = None
    for model_name in ("trainingrun", "finetuningrun"):
        model, ma = _model_admin(request, "training", model_name)
        run = ma.get_queryset(request).filter(pk=pk).select_related("experiment").first() if ma else None
        if run is not None:
            break
    if run is None:
        return JsonResponse({"error": "not found on this front"}, status=404)
    data = ma._report_data(run)
    data.update({
        "pk": run.pk,
        "label": str(run),
        "experiment": run.experiment.name if run.experiment else None,
        "experiment_pk": run.experiment_id,
        "created_at": jsonable(run.created_at),
        "started_at": jsonable(run.started_at),
        "finished_at": jsonable(run.finished_at),
        "last_error": run.last_error or "",
        "results": [
            {
                "pk": r.pk, "run_name": r.run_name, "arch": r.model_arch, "dataset": r.train_dataset_name,
                "best_epoch": r.best_epoch, "best_loss": jsonable(r.best_loss), "error": r.error,
                "val": jsonable(r.val_metrics or {}), "test": jsonable(r.test_metrics or {}),
            }
            for r in run.run_results.all().order_by("run_index")
        ],
        "classic_report": f"{classic_prefix(request)}training/{model_name}/report/?run={run.pk}",
        "classic": f"{classic_prefix(request)}training/{model_name}/{run.pk}/change/",
    })
    return JsonResponse(data)


@require_GET
@api_view
def dataset_labels(request, pk):
    """The label previewer's shell: images, per-image label counts, sources."""
    from console import datasets as datasets_page  # noqa: PLC0415

    _model, ma = _model_admin(request, "fleet", "dataset")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    dataset = ma.get_queryset(request).filter(pk=pk).first()
    if dataset is None:
        return JsonResponse({"error": "unknown dataset"}, status=404)
    return JsonResponse(datasets_page.preview_context(dataset, request.GET))


@api_view
def dataset_duplicates(request, pk):
    """One dataset's duplicate-check verdict (GET), and its one-click fixes (POST).

    POST ``{"action": "recheck" | "prune_shared" | "keep" | "unkeep"}`` runs the
    classic duplicates page's own handler, so the rules (e.g. nothing is pruned
    from a dataset kept as is) live in one place; its messages come back.
    """
    from console import datasets as datasets_page  # noqa: PLC0415

    _model, ma = _model_admin(request, "fleet", "dataset")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    dataset = ma.get_queryset(request).filter(pk=pk).first()
    if dataset is None:
        return JsonResponse({"error": "unknown dataset"}, status=404)
    if request.method == "POST":
        if not ma.has_change_permission(request):
            return JsonResponse({"error": "forbidden"}, status=403)
        try:
            body = json.loads(request.body or b"{}")
        except ValueError:
            return JsonResponse({"error": "bad json"}, status=400)
        action = body.get("action")
        if action not in ("recheck", "prune_shared", "keep", "unkeep"):
            return JsonResponse({"error": f"unknown action {action!r}"}, status=400)
        post = QueryDict(mutable=True)
        post["action"] = action
        request.POST = post
        ma.duplicates_view(request, pk)
        dataset.refresh_from_db()
        return JsonResponse({
            "ok": True,
            "messages": _drain_messages(request),
            **datasets_page.duplicates_context(dataset, classic_prefix(request)),
        })
    if request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)
    return JsonResponse(datasets_page.duplicates_context(dataset, classic_prefix(request)))


@require_GET
@api_view
def dataset_analytics(request):
    """``analyze_selected`` as JSON for ``?ids=1,2``."""
    from console import datasets as datasets_page  # noqa: PLC0415

    _model, ma = _model_admin(request, "fleet", "dataset")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    ids = [i for i in (request.GET.get("ids") or "").split(",") if i.strip().isdigit()]
    if not ids:
        return JsonResponse({"error": "pick at least one dataset"}, status=400)
    datasets = list(ma.get_queryset(request).filter(pk__in=ids))
    if not datasets:
        return JsonResponse({"error": "unknown dataset"}, status=404)
    return JsonResponse(jsonable(datasets_page.analytics(datasets)))


@require_GET
@api_view
def video_eval_analytics(request, pk):
    """The alerts & false alarms page's shell for one video eval, as JSON.

    Same context as ``VideoEvalRunAdmin.analytics_view``; every number keeps
    coming from that admin's own endpoints (``analytics/data/``, ``rules/``,
    ``frames/``, ``thumb/``), which the console calls directly, so the alert
    rule still has one implementation.
    """
    from videos import admin as va  # noqa: PLC0415
    from videos.services import video_analytics, video_eval  # noqa: PLC0415

    _model, ma = _model_admin(request, "videos", "videoevalrun")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    run = ma.get_queryset(request).filter(pk=pk).first()
    if run is None:
        return JsonResponse({"error": "unknown video eval"}, status=404)
    prefix = classic_prefix(request)
    base = f"{prefix}videos/videoevalrun/{run.pk}/analytics/"
    return JsonResponse(jsonable({
        "pk": run.pk,
        "title": str(run),
        "model_label": run.model_label(),
        "pipeline": run.pipeline,
        "test_set": run.test_set_name_snapshot or "videos",
        "test_set_pk": run.test_set_id,
        "frame_stride": run.frame_stride,
        "backend": run.backend,
        "standard_stride": video_eval.STANDARD_FRAME_STRIDE,
        "standard_dets_per_second": video_eval.STANDARD_DETS_PER_SECOND,
        "score_threshold": run.score_threshold,
        "prediction_floor": run.prediction_floor,
        "status": run.status,
        "status_display": run.get_status_display(),
        "has_results": bool(run.results),
        "gt_choices": [{"value": v, "label": l} for v, l in va._gt_choices(run)],
        "scoring_links": [
            {"label": link["label"].replace("📊 ", ""), "url": link["url"]}
            for link in va._scoring_links(run)
        ],
        "default_variants": "1/1" if video_analytics.single_frame(run) else video_analytics.DEFAULT_VARIANTS,
        "single_frame": video_analytics.single_frame(run),
        "clips": video_analytics.clip_index(run),
        "urls": {
            "data": f"{base}data/",
            "rules": f"{base}rules/",
            "best": f"{base}best/",
            "frames": f"{base}frames/",
            "timeline": f"{base}timeline/",
            "thumb": f"{base}thumb/",
            "stream": f"{prefix}videos/video/stream/",
            "segments": f"{prefix}videos/video/0/segments/",
            "classic": base,
            "tracker": f"{base}tracker/",
        },
    }))
