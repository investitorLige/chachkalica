"""Turn what a ModelAdmin would render into JSON the console can draw.

The admin's list_display entries are a mix of model fields (typed values) and
admin methods that return HTML (status badges, links, progress text). Fields
keep their type; HTML is reduced to its text plus the first link it carries,
so nothing an operator could read or click on the classic changelist is lost.
"""

import datetime
import decimal
import html
import re
import uuid

from django.contrib.admin.utils import label_for_field, lookup_field
from django.db import models
from django.utils.functional import Promise

_TAG_RE = re.compile(r"<[^>]+>")
_BREAK_RE = re.compile(r"<br\s*/?>|</(p|div|li|tr)>", re.I)
_HREF_RE = re.compile(r'href="([^"]+)"')
_WS_RE = re.compile(r"\s+")

STATUS_NAMES = {"status", "last_status", "dup_status", "stage", "verify_status", "reannotate_status"}


def html_to_cell(value):
    raw = str(value)
    href = None
    m = _HREF_RE.search(raw)
    if m:
        href = html.unescape(m.group(1))
    raw = _BREAK_RE.sub("\n", raw)
    lines = [_WS_RE.sub(" ", _TAG_RE.sub(" ", line)).strip() for line in raw.split("\n")]
    text = html.unescape("\n".join(l for l in lines if l)).strip()
    # Badges render as "● ok"; the dot is decoration the console redraws.
    text = text.lstrip("●•◆ ").strip()
    return {"text": text, "href": href}


def jsonable(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, datetime.timedelta):
        return value.total_seconds()
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, Promise):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, models.Model):
        return {"label": str(value), "ref": f"{value._meta.app_label}.{value._meta.model_name}", "pk": value.pk}
    return str(value)


def _status_source(name, obj):
    """The raw status a badge-method column is drawn from, if any."""
    if name in STATUS_NAMES:
        return getattr(obj, name, None)
    if "status" in name or name.endswith("_badge"):
        base = name.replace("_badge", "").replace("_display", "")
        for attr in (base, "status", "last_status"):
            val = getattr(obj, attr, None)
            if isinstance(val, str) and val:
                return val
    return None


def column_meta(name, model, model_admin):
    try:
        label = label_for_field(name, model, model_admin)
    except Exception:  # noqa: BLE001 - admin labels are best-effort
        label = name
    kind = "text"
    try:
        field = model._meta.get_field(name)
    except Exception:  # noqa: BLE001
        field = None
    if field is not None:
        if isinstance(field, models.BooleanField):
            kind = "bool"
        elif isinstance(field, (models.IntegerField, models.FloatField, models.DecimalField)):
            kind = "number"
        elif isinstance(field, (models.DateTimeField, models.DateField)):
            kind = "datetime"
        elif isinstance(field, models.ForeignKey):
            kind = "ref"
        if name in STATUS_NAMES:
            kind = "status"
    elif name in STATUS_NAMES or name.endswith("status_badge") or name == "health_badge":
        kind = "status"
    elif name.endswith("_display") and name[: -len("_display")] in STATUS_NAMES:
        kind = "status"  # e.g. dup_status_display: a sentence over a stored status
    label = str(label).strip() or name
    if label == name:  # an admin method with no short_description: "edit_link" -> "Edit link"
        label = name.replace("_", " ").strip().capitalize()
        if label.endswith(" link"):
            label = label[: -len(" link")]
    return {"name": name, "label": label, "kind": kind}


def cell(name, obj, model_admin, kind):
    try:
        f, attr, value = lookup_field(name, obj, model_admin)
    except Exception:  # noqa: BLE001 - a broken column must not break the list
        return {"text": "—"}
    if kind == "status":
        # The badge's own text is what the classic list shows; its first word
        # is the status token, the rest (if any) is detail like "12/40".
        parsed = html_to_cell(value) if value is not None else {"text": ""}
        text = parsed["text"] or ""
        token = text.split(" ")[0] if text and text != "—" else None
        raw = getattr(obj, name, None) if name in STATUS_NAMES else None
        base = name[: -len("_display")] if name.endswith("_display") else None
        if base in STATUS_NAMES:
            raw = getattr(obj, base, None) or "unchecked"
        out = {"status": raw or token or _status_source(name, obj), "text": text}
        if parsed.get("href"):
            out["href"] = parsed["href"]
        return out
    if f is not None and not getattr(f, "choices", None):
        out = {"value": jsonable(value)}
        if isinstance(value, models.Model):
            out = {"text": str(value), "ref": jsonable(value)}
        return out
    if f is not None and getattr(f, "choices", None):
        display = dict(f.flatchoices).get(value, value)
        return {"value": jsonable(value), "text": str(display) if display is not None else None}
    if isinstance(value, bool):
        return {"value": value}
    if isinstance(value, (int, float, decimal.Decimal)):
        return {"value": jsonable(value)}
    if value is None:
        return {"text": None}
    if isinstance(value, models.Model):
        return {"text": str(value), "ref": jsonable(value)}
    return html_to_cell(value)
