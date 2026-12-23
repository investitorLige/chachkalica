"""Add and edit forms the console draws natively.

``GET /api/forms/<app>/<model>/add`` and ``GET /api/forms/<app>/<model>/<pk>``
describe the ModelAdmin's own change form: fieldsets, every field's widget,
value, choices and errors, and each inline formset with a blank row to clone.
``POST`` to the same URL (multipart, the field names the classic form would
post) saves it.

Both go through ``ModelAdmin.changeform_view``, the view behind the classic
add / change page, and read the context it would have rendered. So
``get_form``, ``get_fieldsets``, inlines, ``save_model``, ``save_related``,
``response_add``, permissions, section scoping and the add-to-current-folder
hook all run exactly as on the classic form, and the console only draws it.

Show / hide rules that live in a page's JavaScript on the classic form (e.g.
the experiment's per-pipeline and per-arch fields) are declared to the console
by the ModelAdmin or inline with ``console_form_rules(request)``:

    {field_name: rule}            rule = {"field": "pipeline", "in": [...]}
                                       | {"field": "aug_hflip", "checked": True}
                                       | {"self": "checked"}
                                       | {"all": [rule, ...]} | {"any": [rule, ...]}
    {"__options__": {field_name: {"attr": "variant", "field": "xm_rfdetr_variant"}}}

A rule names sibling fields in the same form (or the same inline row); a
main-form rule may also name ``"<inline prefix>:<field>"``, that field's values
over the inline's live rows (``{"field": "models:arch", "in": ["rtdetr"]}`` holds
while any models row is rtdetr). The
``__options__`` entry filters a select's options: an option carrying
``data-<attr>`` shows only while ``field`` has that value.

A ModelAdmin whose form is a hand-written template (``change_form_template`` /
``add_form_template``) keeps its classic page unless it sets
``console_native_form = True``; ``native_form(ma)`` says which.
"""

import re

from django.contrib.admin import TabularInline, helpers
from django.contrib.admin.widgets import AutocompleteMixin, RelatedFieldWidgetWrapper
from django.core.exceptions import PermissionDenied
from django.forms import widgets as w
from django.http import Http404, HttpResponseRedirect, JsonResponse
from django.template.response import TemplateResponse
from django.urls import path
from django.utils.html import strip_tags

from console.api import _drain_messages, _model_admin, api_view, classic_prefix

MAX_OPTIONS = 2000


def native_form(ma):
    if getattr(ma, "console_native_form", None) is not None:
        return bool(ma.console_native_form)
    return not (getattr(ma, "change_form_template", None) or getattr(ma, "add_form_template", None))


# ── fields ──────────────────────────────────────────────────────────────────


def _unwrap(widget):
    while isinstance(widget, RelatedFieldWidgetWrapper):
        widget = widget.widget
    return widget


def _text(value):
    return re.sub(r"\s+", " ", strip_tags(str(value))).strip()


def _options(ctx):
    opts = []
    for group, options, _index in ctx.get("optgroups", []):
        for o in options:
            data = {k[5:]: str(v) for k, v in (o.get("attrs") or {}).items() if k.startswith("data-")}
            label = str(o["label"])
            if data.get("train-res"):
                label = f"{label} · trained @{data['train-res']}"
            opts.append({
                "value": "" if o["value"] is None else str(o["value"]),
                "label": label,
                "selected": bool(o.get("selected")),
                "disabled": bool((o.get("attrs") or {}).get("disabled")),
                "group": str(group) if group else None,
                "data": data,
            })
            if len(opts) >= MAX_OPTIONS:
                return opts, True
    return opts, False


def _value(v):
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v if x is not None]
    return str(v)


def field_payload(bf, rules=None, option_rules=None):
    """One bound form field as the console draws it. ``name`` is the bare field
    name; the console adds the inline row's prefix when it posts."""
    field = bf.field
    widget = _unwrap(field.widget)
    attrs = bf.build_widget_attrs({}, widget)
    ctx = widget.get_context(bf.html_name, bf.value(), attrs)["widget"]
    wattrs = ctx.get("attrs") or {}
    out = {
        "name": bf.name,
        "label": str(bf.label or bf.name.replace("_", " ").capitalize()),
        "help": _text(field.help_text or ""),
        "required": bool(field.required),
        "errors": [str(e) for e in bf.errors],
        "attrs": {k: str(wattrs[k]) for k in ("min", "max", "step", "placeholder", "rows", "maxlength") if wattrs.get(k) not in (None, "")},
        "disabled": bool(field.disabled),
    }
    if rules and bf.name in rules:
        out["rule"] = rules[bf.name]
    if option_rules and bf.name in option_rules:
        out["option_filter"] = option_rules[bf.name]

    if isinstance(widget, AutocompleteMixin):
        opts, _ = _options(ctx)
        out.update({
            "type": "autocomplete",
            "multiple": bool(widget.allow_multiple_selected),
            "options": [o for o in opts if o["selected"] and o["value"]],
            "autocomplete": {
                "url": str(wattrs.get("data-ajax--url") or ""),
                "app_label": str(wattrs.get("data-app-label") or ""),
                "model_name": str(wattrs.get("data-model-name") or ""),
                "field_name": str(wattrs.get("data-field-name") or ""),
            },
        })
    elif isinstance(widget, w.CheckboxInput):
        out.update({"type": "checkbox", "checked": bool(wattrs.get("checked"))})
    elif isinstance(widget, (w.RadioSelect, w.CheckboxSelectMultiple)):
        opts, truncated = _options(ctx)
        out.update({"type": "checkboxes" if widget.allow_multiple_selected else "radio",
                    "options": opts, "truncated": truncated})
    elif isinstance(widget, w.Select):  # Select, SelectMultiple, NullBooleanSelect
        opts, truncated = _options(ctx)
        out.update({"type": "select", "multiple": bool(widget.allow_multiple_selected),
                    "options": opts, "truncated": truncated})
    elif isinstance(widget, w.MultiWidget):  # SplitDateTimeWidget and friends
        parts = []
        for i, sub in enumerate(ctx.get("subwidgets", [])):
            parts.append({"suffix": f"_{i}", "type": sub.get("type") or "text", "value": _value(sub.get("value"))})
        out.update({"type": "split", "parts": parts})
    elif isinstance(widget, w.FileInput):
        out.update({"type": "file", "multiple": bool(wattrs.get("multiple")),
                    "current": str(bf.value()) if bf.value() and not isinstance(bf.value(), list) else ""})
    elif isinstance(widget, w.Textarea):
        out.update({"type": "textarea", "value": _value(ctx.get("value"))})
    else:
        out.update({"type": str(ctx.get("type") or "text"), "value": _value(ctx.get("value"))})
    return out


def _readonly_payload(arf):
    f = arf.field
    return {
        "name": str(f["name"]),
        "label": str(f.get("label") or f["name"]),
        "help": _text(f.get("help_text") or ""),
        "type": "readonly",
        "text": _text(arf.contents()),
        "errors": [],
    }


def _lines(fieldset, rules, option_rules):
    rows = []
    for line in fieldset:
        row = []
        for af in line:
            if isinstance(af, helpers.AdminReadonlyField):
                row.append(_readonly_payload(af))
            elif not af.field.is_hidden:
                row.append(field_payload(af.field, rules, option_rules))
        if row:
            rows.append(row)
    return rows


def _rules(admin_obj, request):
    hook = getattr(admin_obj, "console_form_rules", None)
    rules = dict(hook(request) or {}) if callable(hook) else {}
    return rules, rules.pop("__options__", {})


def _hidden(form):
    return [[bf.name, _value(bf.value()) if not isinstance(bf.value(), list) else ""] for bf in form.hidden_fields()]


def _form_errors(form):
    return [str(e) for e in form.non_field_errors()]


def _inline(ia_formset, request):
    formset = ia_formset.formset
    opts = ia_formset.opts
    rules, option_rules = _rules(opts, request)
    rows, template = [], None
    for ia_form in ia_formset:
        form = ia_form.form
        payload = {
            "prefix": form.prefix,
            "pk": str(ia_form.original.pk) if ia_form.original is not None else None,
            "label": str(ia_form.original) if ia_form.original is not None else None,
            "sections": [{"title": str(fs.name) if fs.name else None,
                          "description": _text(fs.description or ""),
                          "rows": _lines(fs, rules, option_rules)} for fs in ia_form],
            "hidden": [h for h in _hidden(form) if h[0] != "DELETE"],
            "errors": _form_errors(form) if form.is_bound else [],
            "deleted": bool(form.is_bound and form.data.get(f"{form.prefix}-DELETE")),
            "can_delete": bool(ia_formset.formset.can_delete and ia_form.original is not None
                               and ia_formset.has_delete_permission),
        }
        if form.prefix.endswith("__prefix__"):
            template = payload
        else:
            rows.append(payload)
    return {
        "prefix": formset.prefix,
        "title": str(opts.verbose_name_plural or opts.model._meta.verbose_name_plural),
        "item": str(opts.verbose_name or opts.model._meta.verbose_name),
        "tabular": isinstance(opts, TabularInline),
        "initial_forms": formset.initial_form_count(),
        "min_num": formset.min_num,
        "max_num": formset.max_num,
        "can_add": bool(ia_formset.has_add_permission),
        "rows": rows,
        "template": template,
        "errors": [str(e) for e in formset.non_form_errors()] if formset.is_bound else [],
    }


def describe(ctx, request, ma):
    adminform = ctx["adminform"]
    rules, option_rules = _rules(ma, request)
    form = adminform.form
    return {
        "title": _text(ctx.get("title") or ""),
        "add": bool(ctx.get("add")),
        "can_save": bool(ctx.get("has_add_permission") if ctx.get("add") else ctx.get("has_change_permission")),
        "multipart": bool(ctx.get("has_file_field")),
        "sections": [{"title": str(fs.name) if fs.name else None,
                      "description": _text(fs.description or ""),
                      "collapsed": "collapse" in (fs.classes or ""),
                      "rows": _lines(fs, rules, option_rules)} for fs in adminform],
        "hidden": _hidden(form),
        "errors": _form_errors(form) if form.is_bound else [],
        "inlines": [_inline(f, request) for f in ctx.get("inline_admin_formsets", [])],
    }


# ── view ────────────────────────────────────────────────────────────────────


def _done(request, app_label, model_name, response, obj_pk):
    location = response["Location"]
    m = re.search(rf"/{re.escape(app_label)}/{re.escape(model_name)}/([^/]+)/change/", location)
    pk = m.group(1) if m else obj_pk
    out = {"ok": True, "pk": pk, "messages": _drain_messages(request)}
    if not m:
        # A response_add that sends somewhere else (a studio, a section's front page).
        out["redirect"] = location
    return JsonResponse(out)


@api_view
def change_form(request, app_label, model_name, pk=None):
    model, ma = _model_admin(request, app_label, model_name)
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    classic_base = f"{classic_prefix(request)}{app_label}/{model_name}/"
    classic = f"{classic_base}{pk}/change/" if pk is not None else f"{classic_base}add/"
    if not native_form(ma):
        return JsonResponse({"native": False, "classic": classic})
    if request.method == "POST":
        post = request.POST.copy()
        # Always come back to the object: its pk is in the redirect.
        for k in ("_addanother", "_save", "_saveasnew"):
            post.pop(k, None)
        post["_continue"] = "1"
        request.POST = post
    elif request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)
    try:
        response = ma.changeform_view(request, str(pk) if pk is not None else None)
    except PermissionDenied:
        return JsonResponse({"error": "You can't do that on this front."}, status=403)
    except Http404:
        return JsonResponse({"error": "not found on this front"}, status=404)
    if isinstance(response, HttpResponseRedirect):
        if request.method == "POST":
            return _done(request, app_label, model_name, response, pk)
        # changeform_view redirects a GET for a missing object to the admin index.
        return JsonResponse({"error": "not found on this front"}, status=404)
    if not isinstance(response, TemplateResponse) or not response.context_data or "adminform" not in response.context_data:
        return JsonResponse({"native": False, "classic": classic})
    body = describe(response.context_data, request, ma)
    body.update({
        "native": True,
        "key": f"{app_label}.{model_name}",
        "pk": str(pk) if pk is not None else None,
        "label": str(response.context_data.get("original") or "") if pk is not None else "",
        "verbose_name": str(model._meta.verbose_name),
        "classic": classic,
        "messages": _drain_messages(request),
    })
    return JsonResponse(body, status=200)


urlpatterns = [
    path("forms/<str:app_label>/<str:model_name>/add", change_form),
    path("forms/<str:app_label>/<str:model_name>/<str:pk>", change_form),
]
