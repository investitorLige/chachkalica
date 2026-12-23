"""A VLM's proposed corrections to a dataset's labels and tags.

Started from a dataset ("Review labels and tags with a VLM…") over one
annotator's labels or the dataset's source labels. Unlike tag analytics' verify
-- one wrongness score per frame -- every proposal here is concrete and decided
on its own: keep the label, take the VLM's, or enter a custom value:

* per box: change its class, or remove it;
* per box tag and per frame tag: the VLM's own answer, where it differs;
* new boxes: objects that were missed (grounding families only), each with its
  own box-tag answers.

Each carries the VLM's confidence (0-1), which the review page sorts by.

Nothing reviewed is ever overwritten. Each run makes its own label set -- a
"review" annotator (``fleet.models.Annotator.REVIEW``) at
``target/<dataset>/<origin>-review-<run>/``, laid out like any annotator's
synced output -- as a full copy of the labels it reviews (an annotator's are
synced from Label Studio first), reviews that copy, and writes accepted
corrections into it alone. It can then be picked as "annotator output" for
training, preview, eval or promote like any other annotator.

Up to two VLM calls per frame:

1. grounding (``propose_new_boxes`` only) -- the VLM's own detections, kept as
   candidates where no annotator box overlaps them;
2. review -- the frame with the annotator's boxes *and* the candidates drawn and
   numbered, asking per box for a decision, a class, tag answers and
   confidences, plus the frame tags. A candidate goes through the same review as
   an annotator's box, so a new box is only proposed once the VLM, looking at
   it drawn, keeps it.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import random
import re
import shutil
import string
from pathlib import Path

from django.utils import timezone

from fleet.reconcile import labels, tag_values, txt_format
from fleet.services import datasets as datasets_svc, lsapi
from fleet.services.paths import source_root, target_root
from vlm.models import VlmCorrectionFrame, VlmCorrectionRun
from vlm.services import dataset_runner, label_render, label_review

logger = logging.getLogger(__name__)

#: Label Studio result types that are geometry, and the value key holding each one's label.
GEOMETRY_KEYS = {"rectanglelabels": "rectanglelabels", "polygonlabels": "polygonlabels"}
#: The control a new box is written to (``lsapi.LABEL_TOOLS``' "bbox").
BOX_CONTROL = "bbox"
#: A tag answer's LS result type and value key, by widget.
_TAG_TYPES = {"rating": ("rating", "rating"), "text": ("textarea", "text")}

#: Annotator boxes asked about per frame, as in ``label_review.MAX_TAGGED_BOXES``:
#: past this a small model loses the thread of a long answer.
MAX_REVIEWED_BOXES = 20
#: New-box candidates drawn into one review.
MAX_CANDIDATES = 8
#: A detection overlapping an annotator box this much is that box, not a new one.
NEW_BOX_IOU = 0.3
#: Two candidates overlapping this much are one object.
CANDIDATE_NMS_IOU = 0.5

REVIEW_BASE_TOKENS = 192
REVIEW_TOKENS_PER_BOX = 48
REVIEW_TOKENS_PER_TAG = 32


class StaleFrame(RuntimeError):
    """The annotation changed in Label Studio after the VLM reviewed it."""


# ------------------------------------------------------------------ reading
def result_hash(result) -> str:
    """sha1 of an annotation ``result``'s content, stable across LS endpoints.

    Only the fields that carry meaning go in: the export and the annotation
    endpoint agree on these, but not necessarily on bookkeeping like ``origin``.
    """
    items = sorted(
        (json.dumps([item.get("id"), item.get("from_name"), item.get("type"),
                     item.get("value")], sort_keys=True)
         for item in result or []),
    )
    return hashlib.sha1("\n".join(items).encode("utf-8")).hexdigest()


def regions_from_result(result, classes, specs) -> list[dict]:
    """The annotation's boxes and polygons, in result order, with their tag answers.

    ``bbox`` is normalized top-left ``[x, y, w, h]`` -- what the review page
    draws; a polygon keeps its flat normalized points beside it.
    """
    name_to_index = labels.name_to_index(classes)
    _frame, region_tags = tag_values.collect_answers(result, specs)
    boxes = []
    for item in result or []:
        if item.get("type") not in GEOMETRY_KEYS:
            continue
        obj = txt_format.result_item_to_object(item, name_to_index)
        if obj is None:
            continue
        cx, cy, w, h = obj["bbox"]
        region_id = str(item.get("id"))
        boxes.append({
            "region_id": region_id,
            "kind": "polygon" if obj["polygon"] else "box",
            "class": classes[obj["class_id"]],
            "bbox": [cx - w / 2, cy - h / 2, w, h],
            "polygon": obj["polygon"],
            "tags": region_tags.get(region_id, {}),
        })
    return boxes


def _iou(a, b) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def new_box_candidates(objects, boxes, classes) -> list[dict]:
    """Detections (``txt_format`` objects) that no annotator box already covers."""
    candidates: list[dict] = []
    for obj in objects:
        cx, cy, w, h = obj["bbox"]
        bbox = [cx - w / 2, cy - h / 2, w, h]
        if any(_iou(bbox, box["bbox"]) >= NEW_BOX_IOU for box in boxes):
            continue
        if any(_iou(bbox, other["bbox"]) >= CANDIDATE_NMS_IOU for other in candidates):
            continue
        candidates.append({"class": classes[obj["class_id"]], "bbox": bbox})
        if len(candidates) >= MAX_CANDIDATES:
            break
    return candidates


# ------------------------------------------------------------------ prompt
def _review_tag_lines(specs, numbered) -> list[str]:
    """Tag questions: the frame ones, then each box group's. ``numbered`` is
    ``[(box number, class name)]``."""
    frame = [spec for spec in specs if spec["scope"] == "frame"]
    by_signature: dict[tuple, list[int]] = {}
    for number, class_name in numbered:
        asked = label_review._box_tag_specs(specs, class_name)
        if asked:
            by_signature.setdefault(tuple(s["name"] for s in asked), []).append(number)
    if not frame and not by_signature:
        return []
    lines = ["Also answer these questions (tags) yourself, from what you see. The tag "
             "names may be in another language; interpret them sensibly. Give each "
             'answer as {"answer": <answer>, "confidence": <0-100>}.']
    if frame:
        lines.append('About the whole image (put them in "frame_tags"):')
        lines += [label_review._question(spec) for spec in frame]
    lookup = {spec["name"]: spec for spec in specs}
    for names, numbers in by_signature.items():
        lines.append(f'About box(es) {", ".join(map(str, numbers))} (put them in that '
                     'box\'s "tags"):')
        lines += [label_review._question(lookup[name]) for name in names]
    return lines


def _span(first: int, last: int) -> str:
    return f"Box {first} was" if first == last else f"Boxes {first}-{last} were"


def review_prompt(classes, boxes, candidates, specs) -> str:
    """The review question for annotator ``boxes`` 1..n and ``candidates`` n+1..m."""
    n = len(boxes)
    numbered = ([(i, box["class"]) for i, box in enumerate(boxes, start=1)]
                + [(n + i, c["class"]) for i, c in enumerate(candidates, start=1)])
    drawn = []
    if n:
        drawn.append(f"{_span(1, n)} drawn by a human annotator.")
    if candidates:
        drawn.append(f"{_span(n + 1, n + len(candidates))} (captioned \"new\") proposed by an "
                     "automatic detector and NOT labelled yet.")
    drawn = " ".join(drawn) or "There are no boxes on this image."
    tag_lines = _review_tag_lines(specs, numbered)
    return "\n".join([
        "You are checking the labels of an object detection dataset. Each coloured "
        "box on this image is captioned with its number and class.",
        f"Classes: {', '.join(classes)}.",
        drawn,
        "For EVERY numbered box decide one of:",
        '- "ok": it marks a real object of the class in its caption;',
        '- "relabel": it marks a real object, but of another class from the list '
        '(give that class in "class");',
        '- "remove": it does not mark an object of any of those classes.',
        'and give "confidence", 0-100: how sure you are of that decision.',
        *tag_lines,
        "Answer with ONLY this JSON object and nothing else:",
        '{"boxes": [{"box": <number>, "decision": "ok"|"relabel"|"remove", '
        '"class": "<class>", "confidence": <0-100>'
        + (', "tags": {"<tag>": {"answer": <answer>, "confidence": <0-100>}}' if tag_lines else "")
        + "}]"
        + (', "frame_tags": {"<tag>": {"answer": <answer>, "confidence": <0-100>}}'
           if any(s["scope"] == "frame" for s in specs) else "")
        + "}",
    ])


def review_budget(specs, numbered_classes) -> int:
    frame = sum(1 for spec in specs if spec["scope"] == "frame")
    box_tags = sum(len(label_review._box_tag_specs(specs, c)) for c in numbered_classes)
    return (REVIEW_BASE_TOKENS + REVIEW_TOKENS_PER_BOX * len(numbered_classes)
            + REVIEW_TOKENS_PER_TAG * (frame + box_tags))


# ------------------------------------------------------------------ parsing
def _confidence(raw) -> float | None:
    """A 0-1 confidence from a 0-100 (or already 0-1) answer, or None."""
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if 0 < value <= 1 and not value.is_integer():
        value *= 100
    return min(max(value, 0.0), 100.0) / 100.0


def _tag_answer(spec, raw) -> tuple:
    """``(answer, confidence)`` from ``{"answer", "confidence"}`` or a bare answer."""
    confidence = None
    if isinstance(raw, dict) and "answer" in raw:
        confidence = _confidence(raw.get("confidence"))
        raw = raw.get("answer")
    answer = label_review.normalize_tag_answer(spec, raw)
    if answer in ([], ""):
        answer = None  # an empty answer is "unanswered", as in tag_values
    return answer, confidence


def _decision(raw) -> str:
    text = str(raw or "ok").strip().lower()
    if any(word in text for word in ("remove", "delete", "not", "false", "none")):
        return "remove"
    if any(word in text for word in ("relabel", "wrong", "change", "class")):
        return "relabel"
    return "ok"


def parse_review(text, classes, numbered_classes, specs) -> dict:
    """``{"boxes": {index: {...}}, "frame": {tag: {answer, confidence}}}``.

    ``numbered_classes`` is the class of box 1, 2, ... as drawn; ``index`` is
    the 0-based position in that list. A relabel to the box's own class, or to
    a class the dataset does not have, is read as "ok".
    """
    payload = label_review._json_payload(text, "{")
    if not isinstance(payload, dict):
        raise ValueError("the review answer is not a JSON object")
    lookup = label_review._class_lookup(classes)
    by_name = {spec["name"]: spec for spec in specs}

    raw_boxes = payload.get("boxes") or []
    if isinstance(raw_boxes, dict):
        raw_boxes = [{**(v if isinstance(v, dict) else {}), "box": k} for k, v in raw_boxes.items()]
    boxes: dict[int, dict] = {}
    for entry in raw_boxes:
        if not isinstance(entry, dict):
            continue
        match = re.search(r"\d+", str(entry.get("box")))
        if not match:
            continue
        index = int(match.group()) - 1
        if not 0 <= index < len(numbered_classes) or index in boxes:
            continue
        current = numbered_classes[index]
        decision = _decision(entry.get("decision") or entry.get("verdict"))
        new_class = current
        if decision == "relabel":
            class_id = lookup.get(str(entry.get("class") or "").strip().lower())
            if class_id is None or classes[class_id] == current:
                decision = "ok"
            else:
                new_class = classes[class_id]
        allowed = {s["name"] for s in label_review._box_tag_specs(specs, new_class)}
        tags = {}
        for name, raw in (entry.get("tags") or {}).items() if isinstance(entry.get("tags"), dict) else ():
            if name in allowed:
                answer, confidence = _tag_answer(by_name[name], raw)
                if answer is not None:
                    tags[name] = {"answer": answer, "confidence": confidence}
        boxes[index] = {"decision": decision, "class": new_class,
                        "confidence": _confidence(entry.get("confidence")), "tags": tags}

    frame = {}
    raw_frame = payload.get("frame_tags") or {}
    for name, raw in raw_frame.items() if isinstance(raw_frame, dict) else ():
        spec = by_name.get(name)
        if spec is not None and spec["scope"] == "frame":
            answer, confidence = _tag_answer(spec, raw)
            if answer is not None:
                frame[name] = {"answer": answer, "confidence": confidence}
    return {"boxes": boxes, "frame": frame}


def _same(a, b) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        return sorted(map(str, a)) == sorted(map(str, b))
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().casefold() == b.strip().casefold()
    return a == b


def build_items(boxes, candidates, frame_tags, review) -> list[dict]:
    """Every acceptable change, most confident first.

    Agreements are not items: a box the VLM keeps, a tag it answers the same.
    """
    items: list[dict] = []
    for index, box in enumerate(boxes):
        answer = review["boxes"].get(index)
        if answer is None:
            continue
        region = box["region_id"]
        common = {"region_id": region, "box": index + 1, "confidence": answer["confidence"]}
        if answer["decision"] == "remove":
            items.append({"id": f"remove:{region}", "kind": "remove", "from": box["class"], **common})
        elif answer["decision"] == "relabel":
            items.append({"id": f"class:{region}", "kind": "relabel", "from": box["class"],
                          "to": answer["class"], **common})
        for name, tag in answer["tags"].items():
            current = box["tags"].get(name)
            if _same(current, tag["answer"]):
                continue
            items.append({"id": f"tag:{region}:{name}", "kind": "box_tag", "region_id": region,
                          "box": index + 1, "tag": name, "from": current, "to": tag["answer"],
                          "confidence": tag["confidence"]})
    for k, candidate in enumerate(candidates):
        number = len(boxes) + k + 1
        answer = review["boxes"].get(number - 1)
        if answer is not None and answer["decision"] == "remove":
            continue
        items.append({
            "id": f"new:{k}", "kind": "new_box", "box": number,
            "class": answer["class"] if answer else candidate["class"],
            "bbox": candidate["bbox"],
            "confidence": answer["confidence"] if answer else None,
            "tags": {name: tag["answer"] for name, tag in (answer or {}).get("tags", {}).items()},
        })
    for name, tag in review["frame"].items():
        current = frame_tags.get(name)
        if _same(current, tag["answer"]):
            continue
        items.append({"id": f"frame:{name}", "kind": "frame_tag", "tag": name, "from": current,
                      "to": tag["answer"], "confidence": tag["confidence"]})
    items.sort(key=lambda item: -(item["confidence"] or 0))
    return items


# ------------------------------------------------------------------ writing
def _new_region_id() -> str:
    """A Label Studio-style region id (10 url-safe characters)."""
    return "".join(random.choices(string.ascii_letters + string.digits, k=10))


def _tag_value(spec, answer) -> tuple[str, dict] | None:
    """``(LS result type, value)`` for one tag answer, or None for "no answer"."""
    widget = spec.get("widget")
    if answer is None or answer == [] or answer == "":
        return None
    if widget in _TAG_TYPES:
        result_type, key = _TAG_TYPES[widget]
        return result_type, {key: [str(answer)] if widget == "text" else int(answer)}
    return "choices", {"choices": list(answer) if isinstance(answer, list) else [str(answer)]}


def _set_tag(result: list[dict], spec: dict, answer, region: dict | None) -> None:
    """Write one tag answer into ``result`` in place -- replacing, adding or clearing it.

    A box tag is a result entry sharing its region's ``id`` and repeating its
    geometry; a frame tag is one entry of its own.
    """
    name = spec["name"]
    region_id = region.get("id") if region else None
    existing = next((item for item in result if item.get("from_name") == name
                     and (region is None or item.get("id") == region_id)), None)
    encoded = _tag_value(spec, answer)
    if encoded is None:
        if existing is not None:
            result.remove(existing)
        return
    result_type, value = encoded
    if region is not None:
        geometry = {k: v for k, v in (region.get("value") or {}).items()
                    if k not in GEOMETRY_KEYS.values()}
        value = {**geometry, **value}
    if existing is not None:
        existing["value"] = value
        existing["type"] = result_type
        return
    item = {"id": region_id or _new_region_id(), "from_name": name, "to_name": "image",
            "type": result_type, "value": value, "origin": "manual"}
    if region is not None:
        for key in ("original_width", "original_height", "image_rotation"):
            if key in region:
                item[key] = region[key]
    result.append(item)


def custom_value(item: dict, value, classes, specs):
    """A reviewer's own value for ``item``, normalized; ``ValueError`` if it is not one.

    A class for the box proposals (a custom answer to "remove" is "make it this
    class instead"); for a tag, an answer in that tag's own type, where an empty
    answer clears the tag.
    """
    if item["kind"] in ("relabel", "remove", "new_box"):
        if value not in classes:
            raise ValueError(f"{value!r} is not one of the dataset's classes")
        return value
    spec = next((s for s in specs if s["name"] == item.get("tag")), None)
    if spec is None:
        raise ValueError(f"unknown tag {item.get('tag')!r}")
    if value is None or value == [] or value == "":
        return None
    normalized = label_review.normalize_tag_answer(spec, value)
    if normalized is None or normalized == [] or normalized == "":
        raise ValueError(f"{value!r} is not an answer to {spec['name']}")
    return normalized


def clean_choices(proposals: dict, choices: dict, classes, specs) -> dict:
    """The picks for known proposals, custom values normalized (``ValueError`` if bad)."""
    by_id = {item["id"]: item for item in proposals.get("items") or []}
    cleaned = {}
    for key, pick in (choices or {}).items():
        item = by_id.get(key)
        if item is None:
            continue
        if pick in ("vlm", "keep"):
            cleaned[key] = pick
        elif isinstance(pick, dict) and "custom" in pick:
            cleaned[key] = {"custom": custom_value(item, pick["custom"], classes, specs)}
    return cleaned


def _resolved(item: dict, pick) -> dict:
    """The proposal as the reviewer accepted it: the VLM's value, or their own."""
    if pick == "vlm":
        return item
    value = pick["custom"]
    if item["kind"] == "remove":
        return {**item, "kind": "relabel", "to": value}
    if item["kind"] == "new_box":
        return {**item, "class": value}
    return {**item, "to": value}


def apply_to_result(result, proposals: dict, accepted, specs) -> list[dict]:
    """``result`` with the accepted proposals applied; the input is left alone.

    ``accepted`` is ``{proposal id: "vlm" | {"custom": value}}`` (``"keep"``
    entries are ignored), or a plain list of ids taking the VLM's value.
    """
    result = copy.deepcopy(list(result or []))
    if not isinstance(accepted, dict):
        accepted = {key: "vlm" for key in accepted}
    by_id = {item["id"]: item for item in proposals.get("items") or []}
    chosen = [_resolved(by_id[key], pick) for key, pick in accepted.items()
              if key in by_id and pick != "keep"]
    specs_by_name = {spec["name"]: spec for spec in specs}
    removed = {item["region_id"] for item in chosen if item["kind"] == "remove"}
    regions = {str(item.get("id")): item for item in result if item.get("type") in GEOMETRY_KEYS}
    width, height = txt_format.result_dimensions(result)
    width = width or int(proposals.get("width") or 0)
    height = height or int(proposals.get("height") or 0)

    for item in chosen:
        kind = item["kind"]
        if kind == "relabel" and item["region_id"] not in removed:
            region = regions.get(item["region_id"])
            if region is not None:
                region["value"][GEOMETRY_KEYS[region["type"]]] = [item["to"]]
        elif kind == "box_tag" and item["region_id"] not in removed:
            region = regions.get(item["region_id"])
            spec = specs_by_name.get(item["tag"])
            if region is not None and spec is not None:
                _set_tag(result, spec, item["to"], region)
        elif kind == "frame_tag":
            spec = specs_by_name.get(item["tag"])
            if spec is not None:
                _set_tag(result, spec, item["to"], None)
        elif kind == "new_box":
            x, y, w, h = item["bbox"]
            region = {
                "id": _new_region_id(), "from_name": BOX_CONTROL, "to_name": "image",
                "type": "rectanglelabels", "origin": "manual", "image_rotation": 0,
                "value": {"x": x * 100.0, "y": y * 100.0, "width": w * 100.0,
                          "height": h * 100.0, "rotation": 0, "rectanglelabels": [item["class"]]},
            }
            if width and height:
                region["original_width"], region["original_height"] = width, height
            result.append(region)
            for name, answer in (item.get("tags") or {}).items():
                spec = specs_by_name.get(name)
                if spec is not None:
                    _set_tag(result, spec, answer, region)

    return [item for item in result if str(item.get("id")) not in removed]


# --------------------------------------------------------------- the work
def _scratch(run: VlmCorrectionRun, task_id: int, purpose: str):
    scratch = dataset_runner.scratch_dir()
    scratch.mkdir(parents=True, exist_ok=True)
    return scratch / f"label_corrections_{run.pk}_{task_id}_{purpose}.jpg"


def _detect(run, task_id, image, frame, model, classes) -> tuple[str, list[dict]]:
    """The VLM's own detections on ``frame`` (a decoded image), as txt_format objects."""
    import cv2

    convention = label_review.GROUNDING[model.family]
    height, width = frame.shape[:2]
    fed_w, fed_h = (label_review.qwen_size(width, height) if convention == "pixels"
                    else (width, height))
    fed = (cv2.resize(frame, (fed_w, fed_h), interpolation=cv2.INTER_AREA)
           if (fed_w, fed_h) != (width, height) else frame)
    staged = _scratch(run, task_id, "ground")
    if not cv2.imwrite(str(staged), fed, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
        raise label_review.ReviewError(f"could not stage {image.name} for the backend")
    answer = label_review._infer(str(staged),
                                 label_review._config(model, label_review.REANNOTATE_MAX_TOKENS),
                                 label_review.reannotate_prompt(classes, convention))
    text = answer.get("text", "")
    try:
        return text, label_review.parse_detections(text, classes, fed_w, fed_h, convention)
    except ValueError as exc:
        raise ValueError(f"grounding: {exc}: {text[:200]!r}") from exc


def _drawn(boxes, candidates, classes) -> list[dict]:
    """``label_render`` shapes, captioned with their review numbers."""
    index = labels.name_to_index(classes)
    shapes = []
    for number, box in enumerate(boxes, start=1):
        x, y, w, h = box["bbox"]
        shapes.append({"class_id": index.get(box["class"], 0),
                       "class_name": f"{number} {box['class']}", "kind": box["kind"],
                       "bbox": {"cx": x + w / 2, "cy": y + h / 2, "w": w, "h": h},
                       "polygon": box["polygon"] or []})
    for number, candidate in enumerate(candidates, start=len(boxes) + 1):
        x, y, w, h = candidate["bbox"]
        shapes.append({"class_id": index.get(candidate["class"], 0),
                       "class_name": f"{number} new {candidate['class']}", "kind": "box",
                       "bbox": {"cx": x + w / 2, "cy": y + h / 2, "w": w, "h": h},
                       "polygon": []})
    return shapes


def review_frame(frame: VlmCorrectionFrame, result: list[dict], model) -> VlmCorrectionFrame:
    """Ask ``model`` about one frame's labels (``result``) and store its proposals."""
    import cv2
    from training.services import tag_images

    run = frame.run
    classes, specs = run.classes_snapshot, run.tag_specs_snapshot
    try:
        image, _images_dir = tag_images.image_path(run.dataset_name_snapshot, frame.image)
    except FileNotFoundError as exc:
        raise label_review.ReviewError(str(exc)) from exc
    decoded = cv2.imread(str(image))
    if decoded is None:
        raise label_review.ReviewError(f"could not decode {image.name}")
    height, width = decoded.shape[:2]

    boxes = regions_from_result(result, classes, specs)
    frame_tags, _regions = tag_values.collect_answers(result, specs)
    candidates = []
    if run.propose_new_boxes:
        frame.ground_text, objects = _detect(run, frame.task_id, image, decoded, model, classes)
        candidates = new_box_candidates(objects, boxes, classes)

    reviewed = boxes[:MAX_REVIEWED_BOXES]
    numbered_classes = [b["class"] for b in reviewed] + [c["class"] for c in candidates]
    staged = _scratch(run, frame.task_id, "review")
    staged.write_bytes(label_render.render(image, _drawn(reviewed, candidates, classes)))
    answer = label_review._infer(
        str(staged), label_review._config(model, review_budget(specs, numbered_classes)),
        review_prompt(classes, reviewed, candidates, specs))
    frame.review_text = answer.get("text", "")
    review = parse_review(frame.review_text, classes, numbered_classes, specs)

    # Candidates are numbered after the reviewed boxes, so shift their answers
    # past any boxes beyond MAX_REVIEWED_BOXES before building the items.
    if len(boxes) > len(reviewed):
        review["boxes"] = {(i if i < len(reviewed) else i + len(boxes) - len(reviewed)): a
                           for i, a in review["boxes"].items()}
    items = build_items(boxes, candidates, frame_tags, review)
    frame.proposals = {"width": width, "height": height, "boxes": boxes,
                       "candidates": candidates, "frame_tags": frame_tags, "items": items}
    frame.changes_count = len(items)
    frame.top_confidence = max((item["confidence"] or 0.0 for item in items), default=None)
    frame.status = VlmCorrectionFrame.OK
    frame.error = ""
    return frame


# ------------------------------------------------------------- label sets
# A label file and its tag sidecar entry are turned into the same structure as
# a Label Studio annotation ``result`` -- one region per label row, with the row
# as its id, and the tag answers as LS writes them -- so the review and
# ``apply_to_result`` work on one shape; only reading and writing files differ.

def _row_id(row: int) -> str:
    return f"row{row}"


def _load_sidecar(labels_dir) -> dict | None:
    path = tag_values.tags_path(labels_dir)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def source_result(text: str | None, classes, entry: dict | None, specs) -> list[dict]:
    """A label file's text and its sidecar entry, as an LS ``result``."""
    width, height, objects = txt_format.parse_label_text(text) if text else (0, 0, [])
    mapping = txt_format.index_to_name(classes)
    result: list[dict] = []
    regions: dict[int, dict] = {}
    for row, obj in enumerate(objects):
        item = txt_format.object_to_result_item(obj, mapping, width=width, height=height)
        if item is None:
            # Rewriting the file would drop the row, and its tags with it.
            raise label_review.ReviewError(
                f"row {row + 1} has class id {obj['class_id']}, which classes.txt does not "
                "have — fix the labels first")
        item["id"] = _row_id(row)
        result.append(item)
        regions[row] = item
    specs_by_name = {spec["name"]: spec for spec in specs}
    for name, answer in ((entry or {}).get("frame") or {}).items():
        spec = specs_by_name.get(name)
        encoded = _tag_value(spec, answer) if spec else None
        if encoded is not None:
            result.append({"id": f"frame-{name}", "from_name": name, "to_name": "image",
                           "type": encoded[0], "value": encoded[1]})
    for box in (entry or {}).get("boxes") or []:
        region = regions.get(box.get("row"))
        if region is None:
            continue
        for name, answer in (box.get("tags") or {}).items():
            spec = specs_by_name.get(name)
            if spec is not None:
                _set_tag(result, spec, answer, region)
    return result


def origin_dir(run: VlmCorrectionRun) -> Path:
    """The labels the run reviews: the source labels/, or the annotator's synced output."""
    if run.label_source == VlmCorrectionRun.SOURCE:
        return source_root() / run.dataset_name_snapshot / datasets_svc.LABELS_SUBDIR
    return target_root() / run.dataset_name_snapshot / run.annotator_snapshot


def output_username(run: VlmCorrectionRun) -> str:
    origin = "source" if run.label_source == VlmCorrectionRun.SOURCE else run.annotator_snapshot
    return f"{origin}-review-{run.pk}"


def write_coco(run: VlmCorrectionRun) -> None:
    """The output set's ``<username>.coco.json``, as sync writes one per annotator."""
    from fleet.reconcile import coco, writer

    label_dir = Path(run.output_dir)
    username = label_dir.name
    document = coco.build_coco(label_dir, run.classes_snapshot)
    writer.write_atomic(writer.coco_path(target_root(), run.dataset_name_snapshot, username),
                        json.dumps(document, indent=2))


def ensure_output(run: VlmCorrectionRun) -> Path:
    """The run's own label set, created on first need as a full copy of its origin.

    A "review" annotator at ``target/<dataset>/<origin>-review-<run>/`` with
    every label file (keeping any nesting) and the tag sidecar, so it is a
    complete label set from the start that accepted corrections then edit.
    """
    from fleet.models import Annotator

    if run.output_dir and Path(run.output_dir).is_dir() and run.output_annotator_id:
        return Path(run.output_dir)
    username = output_username(run)
    annotator, _created = Annotator.objects.get_or_create(
        username=username, defaults={"kind": Annotator.REVIEW})
    output = target_root() / run.dataset_name_snapshot / username
    origin = origin_dir(run)
    output.mkdir(parents=True, exist_ok=True)
    if origin.is_dir():
        for label_file in origin.rglob("*.txt"):
            if label_file.name == "classes.txt":
                continue
            destination = output / label_file.relative_to(origin)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(label_file, destination)
        sidecar = tag_values.tags_path(origin)
        if sidecar.exists():
            document = json.loads(sidecar.read_text(encoding="utf-8"))
            document["annotator"] = username
            tag_values.tags_path(output).write_text(json.dumps(document, indent=2),
                                                    encoding="utf-8")
    run.output_annotator = annotator
    run.output_dir = str(output)
    run.save(update_fields=["output_annotator", "output_dir"])
    write_coco(run)
    return output


def _label_frames(run: VlmCorrectionRun):
    """``(position, image name, result loader)`` for each image the run reviews.

    Images with a label file or a tag answer -- an empty file is a reviewed
    negative -- and, when new boxes are asked for, the unlabelled ones too.
    """
    labels_dir = Path(run.labels_dir)
    directory = dataset_runner.dataset_dir(run.dataset_name_snapshot)
    images_dir = lsapi.image_source_dir(directory)
    sidecar = (_load_sidecar(labels_dir) or {}).get("images") or {}
    for position, image in enumerate(lsapi.list_dataset_images(directory), start=1):
        _dir, label_file = label_review.label_location(labels_dir, image, images_dir)
        if label_file is None and image.name not in sidecar and not run.propose_new_boxes:
            continue
        yield position, image.name, lambda image=image, label_file=label_file: source_result(
            label_review.read_labels(label_file), run.classes_snapshot,
            sidecar.get(image.name), run.tag_specs_snapshot)


def _read_labels(run: VlmCorrectionRun, labels_dir: Path, image_name: str):
    """``(image, label dir, label file, text, result)`` as the files are now."""
    from training.services import tag_images

    image, images_dir = tag_images.image_path(run.dataset_name_snapshot, image_name)
    directory, label_file = label_review.label_location(labels_dir, image, images_dir)
    text = label_review.read_labels(label_file)
    entry = ((_load_sidecar(labels_dir) or {}).get("images") or {}).get(image_name)
    result = source_result(text, run.classes_snapshot, entry, run.tag_specs_snapshot)
    return image, directory, label_file, text, result


def _write_labels(run: VlmCorrectionRun, labels_dir: Path, image_name: str,
                  updated: list[dict]) -> None:
    """Write an updated result back as the image's label file and sidecar entry."""
    import cv2

    from fleet.reconcile import writer

    image, directory, label_file, text, _result = _read_labels(run, labels_dir, image_name)
    name_to_index = labels.name_to_index(run.classes_snapshot)
    _w, _h, objects = txt_format.result_to_image(updated, name_to_index)

    # Keep the file's own dialect, as label_review.reannotate does: the app's
    # "width height" header where the file (or its directory) has one.
    width, height = (txt_format.parse_label_text(text)[:2] if text else (0, 0))
    has_header = width > 0 or (text is None and label_review._directory_uses_header(directory))
    if has_header:
        if not (width and height):
            decoded = cv2.imread(str(image))
            height, width = decoded.shape[:2] if decoded is not None else (0, 0)
        body = txt_format.objects_to_text(width, height, objects)
    else:
        body = "".join(txt_format.objects_to_text(0, 0, objects).splitlines(True)[1:])
    target = label_file or label_review.new_label_path(directory, image.name)
    writer.write_atomic(target, body)

    specs = run.tag_specs_snapshot
    frame, regions = tag_values.collect_answers(updated, specs)
    entry = tag_values.image_entry(objects, frame, regions)
    document = _load_sidecar(labels_dir)
    if document is None:
        if entry is None:
            return
        document = tag_values.build_document(dataset=run.dataset_name_snapshot,
                                             annotator=labels_dir.name, specs=specs, images={})
    images = document.setdefault("images", {})
    if entry is None:
        images.pop(image_name, None)
    else:
        images[image_name] = entry
    document["images"] = dict(sorted(images.items()))
    writer.write_atomic(tag_values.tags_path(labels_dir), json.dumps(document, indent=2))


# --------------------------------------------------------------- the run
def run(run: VlmCorrectionRun) -> dict:
    """Make the run's output label set, then review its frames one by one."""
    from fleet.services import sync as sync_svc

    model = run.vlm_model
    if model is None:
        raise RuntimeError("the run's VLM model was deleted")
    run.status = VlmCorrectionRun.RUNNING
    run.started_at = timezone.now()
    run.save(update_fields=["status", "started_at"])

    if run.label_source == VlmCorrectionRun.ANNOTATOR and run.project is not None:
        # Copy the annotator's labels as Label Studio has them now, not as the
        # last sync left them -- sync is what writes that folder.
        try:
            sync_svc.sync_project(run.project)
        except Exception as exc:  # noqa: BLE001 - the last synced labels still review
            logger.warning("sync before label review failed: %s", exc)
            run.last_error = (f"could not sync from Label Studio first ({exc}); "
                              "reviewing the labels as last synced")[:2000]
    run.labels_dir = str(ensure_output(run))
    run.save(update_fields=["labels_dir", "last_error"])

    work = list(_label_frames(run))
    if run.image_limit:
        work = work[:run.image_limit]
    run.frames_total = len(work)
    run.save(update_fields=["frames_total"])

    cancelled = False
    for position, name, load in work:
        run.refresh_from_db(fields=["status"])
        if run.status == VlmCorrectionRun.CANCEL_REQUESTED:
            cancelled = True
            break
        frame, _created = VlmCorrectionFrame.objects.update_or_create(
            run=run, task_id=position, defaults={"image": name})
        try:
            result = load()
            frame.result_hash = result_hash(result)
            review_frame(frame, result, model)
        except Exception as exc:  # noqa: BLE001 - one bad frame must not stop the run
            logger.warning("label correction failed on %s: %s", name, exc)
            frame.status = VlmCorrectionFrame.ERROR
            frame.error = str(exc)[:2000]
            run.errors_count += 1
            run.last_error = f"{name}: {exc}"[:2000]
        frame.save()
        run.frames_done += 1
        run.save(update_fields=["frames_done", "errors_count", "last_error"])

    run.status = VlmCorrectionRun.CANCELLED if cancelled else VlmCorrectionRun.OK
    run.finished_at = timezone.now()
    run.save(update_fields=["status", "finished_at"])
    return {"frames": run.frames_done, "errors": run.errors_count, "cancelled": cancelled}


def apply(frame: VlmCorrectionFrame, picks) -> VlmCorrectionFrame:
    """Write the reviewer's picks for one frame into the run's output label set.

    ``picks`` is ``{proposal id: "vlm" | "keep" | {"custom": value}}`` (or a
    list of ids taking the VLM's value). The reviewed labels themselves -- source
    labels or Label Studio -- are never touched. Accepting nothing still marks
    the frame done. Refuses (``StaleFrame``) when the frame's labels in the
    output set changed since the review, rather than overwrite them.
    """
    run = frame.run
    if not isinstance(picks, dict):
        picks = {key: "vlm" for key in picks}
    picks = clean_choices(frame.proposals, picks, run.classes_snapshot, run.tag_specs_snapshot)
    accepted = {key: pick for key, pick in picks.items() if pick != "keep"}
    if accepted:
        output = ensure_output(run)
        current = _read_labels(run, output, frame.image)[4]
        if result_hash(current) != frame.result_hash:
            frame.status = VlmCorrectionFrame.STALE
            frame.save(update_fields=["status"])
            raise StaleFrame(f"{frame.image}'s labels changed after the review")
        updated = apply_to_result(current, frame.proposals, accepted, run.tag_specs_snapshot)
        _write_labels(run, output, frame.image, updated)
        frame.result_hash = result_hash(_read_labels(run, output, frame.image)[4])
    frame.choices = picks
    frame.applied = sorted(accepted)
    frame.applied_at = timezone.now()
    frame.status = VlmCorrectionFrame.APPLIED
    frame.save(update_fields=["choices", "applied", "applied_at", "status", "result_hash"])
    return frame
