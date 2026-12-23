"""The console's own image box labeller for dataset projects.

A replacement for the Label Studio labelling screen, limited to what the
projects actually use: bounding boxes with a class, the dataset's box-wide tags
on each box and its frame-wide tags on the image.

Nothing new downstream. The labeller reads a project's tasks from the
annotator's Label Studio and saves back *into* it, as that annotator's
annotation on the task, in exactly the result format the Label Studio editor
writes (:mod:`fleet.reconcile.txt_format`, :mod:`fleet.reconcile.tag_values`).
So the webhook, sync, promote and Tag analytics read a box drawn here the same
as one drawn in Label Studio, and either tool can carry on where the other left
off. The per-image ``.txt`` is also written straight away (what the webhook
would write), so the target tree is current even if the webhook is not set up.

Regions this labeller does not edit (polygons, SAM keypoints, and tag answers
hung off them) are kept as they are on save.

A task with no annotation opens on its latest prediction (the pre-annotation
Label Studio would show); saving turns it into the annotation.
"""

from __future__ import annotations

import secrets
import string
from pathlib import Path

import requests

from fleet.reconcile import txt_format
from fleet.services import lsapi
from fleet.services.paths import annotator_base_url, source_root

BOX_CONTROL = "bbox"
_RECT = "rectanglelabels"
_ID_ALPHABET = string.ascii_letters + string.digits

#: Label Studio result ``type`` and value key per tag widget.
_WIDGET_TYPE = {
    "checkbox": ("choices", "choices"),
    "radio": ("choices", "choices"),
    "dropdown": ("choices", "choices"),
    "multiselect": ("choices", "choices"),
    "rating": ("rating", "rating"),
    "text": ("textarea", "text"),
}
_SINGLE = {"radio", "dropdown"}


class LabelError(ValueError):
    """A problem to show the person labelling (bad input or Label Studio refused)."""


def _region_id() -> str:
    return "".join(secrets.choice(_ID_ALPHABET) for _ in range(10))


# ── project context ──────────────────────────────────────────────────────────


def classes_file(project) -> Path:
    return source_root() / project.dataset.name / "classes.txt"


def classes(project) -> list[str]:
    path = classes_file(project)
    if not path.is_file():
        raise LabelError(f"{path} is missing: the dataset has no classes.txt.")
    names, tools = lsapi.parse_classes_file(path)
    if not any(lsapi.LABEL_TOOLS.get(t, ("", ""))[1] == BOX_CONTROL for t in tools):
        raise LabelError("This dataset's label config has no box tool (classes.txt '# tools:' leaves out bbox).")
    return names


def tag_specs(project) -> list[dict]:
    return [tag.to_spec() for tag in project.dataset.annotation_tags()]


def _ls(project) -> tuple[str, dict]:
    annotator = project.annotator
    if project.ls_project_id is None:
        raise LabelError("This project has no Label Studio project yet: set the dataset up first.")
    return annotator_base_url(annotator), lsapi._auth(annotator.token)


def _call(method: str, url: str, headers: dict, **kwargs):
    try:
        response = requests.request(method, url, headers=headers, timeout=30, **kwargs)
    except requests.RequestException as exc:
        raise LabelError(f"Label Studio is not reachable: {exc}") from None
    if response.status_code >= 400:
        raise LabelError(f"Label Studio answered {response.status_code}: {response.text[:300]}")
    return response.json() if response.content else {}


def _latest(items: list[dict]) -> dict | None:
    return max(items, key=lambda a: a.get("id", 0)) if items else None


def task_summary(task: dict) -> dict:
    """One row of the image list: name, and whether it is labelled yet."""
    annotations = task.get("annotations") or []
    live = [a for a in annotations if not a.get("was_cancelled")]
    annotation = _latest(live)
    if annotation is not None:
        state = "labelled"
        boxes = sum(1 for r in annotation.get("result") or [] if r.get("type") == _RECT)
    elif annotations:
        state, boxes = "skipped", 0
    elif task.get("predictions"):
        state = "prediction"
        boxes = sum(1 for r in (_latest(task["predictions"]) or {}).get("result") or []
                    if r.get("type") == _RECT)
    else:
        state, boxes = "empty", 0
    return {
        "id": task["id"],
        "name": txt_format.image_filename_from_value((task.get("data") or {}).get("image")) or "",
        "state": state,
        "boxes": boxes,
    }


def list_tasks(project) -> list[dict]:
    url, headers = _ls(project)
    tasks = lsapi.list_project_tasks(ls_url=url, api_token=project.annotator.token,
                                     project_id=project.ls_project_id)
    return sorted((task_summary(t) for t in tasks), key=lambda t: t["id"])


def _get_task(project, task_id: int) -> dict:
    url, headers = _ls(project)
    task = _call("GET", f"{url}/api/tasks/{int(task_id)}", headers)
    if task.get("project") not in (None, project.ls_project_id):
        raise LabelError("That task belongs to another project.")
    return task


def image_path(project, name: str) -> Path | None:
    """The dataset image called ``name``, or None (no path tricks, must exist)."""
    if not name or "/" in name or "\\" in name or name.startswith("."):
        return None
    path = lsapi.image_source_dir(source_root() / project.dataset.name) / name
    return path if path.is_file() else None


# ── LS result <-> boxes ──────────────────────────────────────────────────────


def _answer(widget: str, value: dict):
    from fleet.reconcile import tag_values  # noqa: PLC0415

    return tag_values.normalize_value(widget, value)


def parse_result(result: list[dict], specs: list[dict]) -> dict:
    """Split a Label Studio result into what the labeller edits and what it keeps."""
    by_name = {s["name"]: s for s in specs}
    boxes: dict[str, dict] = {}
    for item in result or []:
        if item.get("type") != _RECT:
            continue
        v = item.get("value") or {}
        labels = v.get(_RECT) or []
        rid = str(item.get("id") or _region_id())
        boxes[rid] = {
            "id": rid,
            "label": labels[0] if labels else "",
            "x": float(v.get("x", 0)) / 100, "y": float(v.get("y", 0)) / 100,
            "w": float(v.get("width", 0)) / 100, "h": float(v.get("height", 0)) / 100,
            "tags": {},
        }
    frame: dict = {}
    kept: list[dict] = []
    for item in result or []:
        if item.get("type") == _RECT:
            continue
        spec = by_name.get(item.get("from_name"))
        if spec is None:
            kept.append(item)
            continue
        answer = _answer(spec["widget"], item.get("value") or {})
        if spec["scope"] == "region":
            box = boxes.get(str(item.get("id")))
            if box is None:
                kept.append(item)  # an answer on a polygon: not ours to edit
            elif answer is not None:
                box["tags"][spec["name"]] = answer
        elif answer is not None:
            frame[spec["name"]] = answer
    return {"boxes": list(boxes.values()), "frame_tags": frame, "kept": kept}


def task_view(project, task_id: int) -> dict:
    task = _get_task(project, task_id)
    specs = tag_specs(project)
    live = [a for a in task.get("annotations") or [] if not a.get("was_cancelled")]
    annotation = _latest(live)
    if annotation is not None:
        source, result = "annotation", annotation.get("result") or []
    elif task.get("predictions"):
        source, result = "prediction", (_latest(task["predictions"]) or {}).get("result") or []
    else:
        source, result = "none", []
    parsed = parse_result(result, specs)
    width, height = txt_format.result_dimensions(result)
    return {
        **task_summary(task),
        "source": source,
        "annotation_id": annotation.get("id") if annotation else None,
        "updated_at": (annotation or {}).get("updated_at"),
        "boxes": parsed["boxes"],
        "frame_tags": parsed["frame_tags"],
        "kept": len(parsed["kept"]),
        "width": width,
        "height": height,
    }


def _clean_answer(spec: dict, raw):
    """Validate one tag answer; None when unanswered."""
    widget = spec["widget"]
    name = spec["name"]
    if raw in (None, "", []):
        return None
    if widget in _WIDGET_TYPE and _WIDGET_TYPE[widget][0] == "choices":
        values = raw if isinstance(raw, list) else [raw]
        values = [str(v) for v in values]
        bad = [v for v in values if v not in spec["choices"]]
        if bad:
            raise LabelError(f"{name}: {bad[0]!r} is not one of its options.")
        if widget in _SINGLE and len(values) > 1:
            raise LabelError(f"{name} takes one answer.")
        return values
    if widget == "rating":
        try:
            rating = int(raw)
        except (TypeError, ValueError):
            raise LabelError(f"{name} is a star rating.") from None
        if not 1 <= rating <= int(spec.get("max_rating") or 5):
            raise LabelError(f"{name} is out of range.")
        return rating
    text = str(raw).strip()
    return text[:2000] or None


def _applies(spec: dict, label: str) -> bool:
    return not spec.get("classes") or label in spec["classes"]


def build_result(body: dict, *, class_names: list[str], specs: list[dict],
                 kept: list[dict]) -> list[dict]:
    """Validate the posted labels into a Label Studio result list."""
    try:
        width, height = int(body.get("width") or 0), int(body.get("height") or 0)
    except (TypeError, ValueError):
        raise LabelError("Bad image size.") from None
    boxes = body.get("boxes")
    if not isinstance(boxes, list):
        raise LabelError("Expected a list of boxes.")
    frame_tags = body.get("frame_tags") or {}
    if not isinstance(frame_tags, dict):
        raise LabelError("Expected frame tags as an object.")
    region_specs = [s for s in specs if s["scope"] == "region"]
    frame_specs = [s for s in specs if s["scope"] != "region"]
    size = {"original_width": width, "original_height": height, "image_rotation": 0} if width and height else {}

    result: list[dict] = []
    missing: list[str] = []
    seen: set[str] = set()
    for n, box in enumerate(boxes, 1):
        if not isinstance(box, dict):
            raise LabelError(f"Box {n} is not an object.")
        label = str(box.get("label") or "")
        if label not in class_names:
            raise LabelError(f"Box {n}: {label!r} is not a class of this dataset.")
        try:
            x, y, w, h = (min(max(float(box.get(k)), 0.0), 1.0) for k in ("x", "y", "w", "h"))
        except (TypeError, ValueError):
            raise LabelError(f"Box {n} has a bad position.") from None
        w, h = min(w, 1 - x), min(h, 1 - y)
        if w <= 0 or h <= 0:
            raise LabelError(f"Box {n} is empty.")
        rid = str(box.get("id") or "")[:32] or _region_id()
        while rid in seen:
            rid = _region_id()
        seen.add(rid)
        geometry = {"x": x * 100, "y": y * 100, "width": w * 100, "height": h * 100, "rotation": 0}
        result.append({**size, "value": {**geometry, _RECT: [label]}, "id": rid,
                       "from_name": BOX_CONTROL, "to_name": "image", "type": _RECT})
        answers = box.get("tags") or {}
        for spec in region_specs:
            if not _applies(spec, label):
                continue
            answer = _clean_answer(spec, answers.get(spec["name"]))
            if answer is None:
                if spec.get("required"):
                    missing.append(f"box {n} ({label}): {spec['name']}")
                continue
            kind, key = _WIDGET_TYPE[spec["widget"]]
            value = [answer] if kind == "textarea" else answer
            result.append({**size, "value": {**geometry, key: value}, "id": rid,
                           "from_name": spec["name"], "to_name": "image", "type": kind})
    for spec in frame_specs:
        answer = _clean_answer(spec, frame_tags.get(spec["name"]))
        if answer is None:
            if spec.get("required"):
                missing.append(f"image: {spec['name']}")
            continue
        kind, key = _WIDGET_TYPE[spec["widget"]]
        value = [answer] if kind == "textarea" else answer
        result.append({"value": {key: value}, "id": _region_id(),
                       "from_name": spec["name"], "to_name": "image", "type": kind})
    if missing:
        raise LabelError("Required tags not answered — " + "; ".join(missing[:6])
                         + (f" (+{len(missing) - 6} more)" if len(missing) > 6 else ""))
    return result + kept


def save(project, task_id: int, body: dict) -> dict:
    """Write the posted labels as the annotator's annotation on the task."""
    task = _get_task(project, task_id)
    specs = tag_specs(project)
    class_names = classes(project)
    live = [a for a in task.get("annotations") or [] if not a.get("was_cancelled")]
    annotation = _latest(live)
    # The page edited whatever it opened on: the annotation, else the prediction.
    base = annotation if annotation is not None else _latest(task.get("predictions") or [])
    kept = parse_result((base or {}).get("result") or [], specs)["kept"]
    result = build_result(body, class_names=class_names, specs=specs, kept=kept)

    url, headers = _ls(project)
    if annotation is not None:
        _call("PATCH", f"{url}/api/annotations/{annotation['id']}/", headers, json={"result": result})
    else:
        _call("POST", f"{url}/api/tasks/{int(task_id)}/annotations/", headers,
              json={"result": result, "project": project.ls_project_id})

    # What the webhook writes for this event, so the target tree is current now.
    from fleet.views import _name_to_index, _write_from_result  # noqa: PLC0415
    from fleet.services.paths import target_root  # noqa: PLC0415

    filename = txt_format.image_filename_from_value((task.get("data") or {}).get("image"))
    if filename:
        name_to_index, num_classes = _name_to_index(source_root(), project.dataset.name)
        _write_from_result(target_root(), project.dataset.name, project.annotator.username,
                           filename, result, name_to_index, num_classes)
    return task_view(project, task_id)
