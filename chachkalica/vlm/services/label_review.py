"""A VLM's second opinion on an annotator's labels, and a VLM re-annotation.

Two questions, asked one image at a time from a tag-analytics bucket:

* **Verify** — how wrong are this image's labels? The annotator's boxes are
  drawn onto the frame (the same burned-in rendering the dataset-run report
  uses, :mod:`vlm.services.label_render`) and the VLM is asked to score them
  0–100 and say why. Any family can answer it: it is a question about a
  picture, and the answer is a number in JSON.
* **Re-annotate** — replace the image's label file with the VLM's own boxes.
  That needs a model that can *ground*, i.e. answer with coordinates, which
  of the catalogue's families only Qwen2.5-VL and Gemma 4 do reliably
  (:data:`GROUNDING_FAMILIES`) — each in its own convention.

Gemma 4 answers ``box_2d`` as ``[ymin, xmin, ymax, xmax]`` on a 0–1000 grid
over the whole image, the Gemini convention, so its frame is sent as it is.

Qwen2.5-VL answers grounding in absolute pixels *of the image it was fed after
its processor resized it* (``smart_resize``: both sides rounded to a multiple
of 28, total pixels bounded). Rather than reproduce that rounding here, the
frame is resized beforehand to a size the processor leaves alone — sides
already multiples of 28, pixels within bounds — so the coordinates that come
back are in a frame whose size is known exactly.

Both write their inputs to the shared ``data/`` mount for the backend to read
(see :mod:`vlm.services.backend`), one scratch name per review row.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from pathlib import Path

from django.utils import timezone

from fleet.reconcile import txt_format
from fleet.services import datasets as datasets_svc
from vlm.models import VlmLabelReview, VlmModel
from vlm.services import backend, dataset_runner, label_render

logger = logging.getLogger(__name__)

#: Families whose answers carry usable box coordinates, and in what convention:
#: ``pixels`` -- xyxy in pixels of the frame the model was fed (Qwen2.5-VL);
#: ``yx1000`` -- yxyx on a 0-1000 grid over the frame (Gemma 4).
GROUNDING = {"qwen2_vl": "pixels", "gemma4": "yx1000"}
GROUNDING_FAMILIES = frozenset(GROUNDING)

#: Answer budgets. A verdict is one short JSON object; a re-annotation is a
#: JSON list that grows with the number of objects in the frame.
VERIFY_MAX_TOKENS = 256
#: Extra answer budget per tag question asked (frame tags once, box tags per box).
VERIFY_TOKENS_PER_ANSWER = 24
#: Boxes per frame whose box tags are asked about; past this the answer gets
#: long enough that small models lose the thread, and the verdict with it.
MAX_TAGGED_BOXES = 20

#: Annotation-tag widgets, by the kind of answer they take.
MULTI_WIDGETS = frozenset({"checkbox", "multiselect"})
SINGLE_WIDGETS = frozenset({"radio", "dropdown"})
REANNOTATE_MAX_TOKENS = 2048

#: Most images one "Verify through VLM" click will queue. A VLM answer costs a
#: second or more, so a 5,000-image bucket is an afternoon of GPU; the bucket's
#: worst entries come first, so the cap keeps the ones worth asking about.
MAX_VERIFY_IMAGES = 300

#: Qwen2.5-VL's patch-merge factor and the pixel budget its processor would
#: otherwise resize into (``max_pixels`` = 1280 * 28 * 28 by default).
_QWEN_FACTOR = 28
_QWEN_MAX_PIXELS = 1280 * 28 * 28
_QWEN_MIN_PIXELS = 56 * 56


class ReviewError(RuntimeError):
    """Something about this one image that a retry will not fix."""


# --------------------------------------------------------------- label files
def labels_hash(text: str | None) -> str:
    return hashlib.sha1((text if text is not None else "\0none").encode("utf-8")).hexdigest()


def label_location(labels_dir: Path, image: Path, images_dir: Path) -> tuple[Path, Path | None]:
    """``(directory, label file or None)`` for one image.

    The same lookup as ``training.services.tag_images.label_boxes``: the
    image's own relative path under ``labels_dir`` in a nested dataset, flat in
    the rest. Where there is no file yet, the directory is the nested one if it
    exists, so a new file lands beside its siblings.
    """
    labels_dir = Path(labels_dir)
    try:
        relative = image.parent.relative_to(images_dir)
    except ValueError:
        relative = Path()
    candidates = list(dict.fromkeys((labels_dir / relative, labels_dir)))
    for directory in candidates:
        found = datasets_svc.find_label_file(directory, image.name)
        if found is not None:
            return directory, found
    return next((d for d in candidates if d.is_dir()), labels_dir), None


def new_label_path(directory: Path, image_name: str) -> Path:
    """Where a label file for an image that has none should be written.

    Both ``img.jpg.txt`` and ``img.txt`` are in use (see
    ``datasets.find_label_file``); follow whichever the directory already uses.
    """
    for sibling in directory.glob("*.txt"):
        if sibling.name == "classes.txt":
            continue
        if Path(sibling.stem).suffix:
            return directory / f"{image_name}.txt"
        return directory / f"{Path(image_name).stem}.txt"
    return directory / f"{image_name}.txt"


def read_labels(label_file: Path | None) -> str | None:
    if label_file is None:
        return None
    return label_file.read_text(encoding="utf-8")


def shapes_from_text(text: str | None, class_names) -> list[dict]:
    """What ``datasets.label_shapes`` returns, from label text rather than a file."""
    if not text:
        return []
    _w, _h, objects = txt_format.parse_label_text(text)
    shapes = []
    for obj in objects:
        class_id = obj["class_id"]
        cx, cy, w, h = obj["bbox"]
        shapes.append({
            "class_id": class_id,
            "class_name": (class_names[class_id] if 0 <= class_id < len(class_names)
                           else str(class_id)),
            "kind": "polygon" if obj.get("polygon") else "box",
            "bbox": {"cx": cx, "cy": cy, "w": w, "h": h},
            "polygon": obj.get("polygon") or [],
        })
    return shapes


def boxes_from_text(text: str | None) -> list[list[float]]:
    """Every box of some label text as normalized xyxy, in row order."""
    if not text:
        return []
    _w, _h, objects = txt_format.parse_label_text(text)
    return [[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
            for cx, cy, w, h in (obj["bbox"] for obj in objects)]


# ------------------------------------------------------------------ parsing
def _json_payload(text: str, opener: str):
    """The first JSON value starting with ``opener`` in a model answer.

    Models wrap JSON in ```json fences, prefix it with a sentence, or trail it
    with one; the value itself is the part between the first opener and its
    matching closer.
    """
    text = re.sub(r"```(?:json)?", "", text or "")
    start = text.find(opener)
    if start < 0:
        raise ValueError("no JSON in the answer")
    closer = "}" if opener == "{" else "]"
    depth, in_string, escaped = 0, False, False
    for position in range(start, len(text)):
        char = text[position]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return json.loads(text[start:position + 1])
    # A truncated answer (max_new_tokens ran out mid-list): keep every complete
    # object rather than losing the whole frame to the last one.
    if opener == "[":
        objects = re.findall(r"\{[^{}]*\}", text[start:])
        if objects:
            return json.loads("[" + ",".join(objects) + "]")
    raise ValueError("unterminated JSON in the answer")


def parse_verdict(text: str) -> dict:
    """``{"wrongness": 0..1, "reason", "issues"}`` from a verify answer.

    Falls back to the first number after "wrong" when the model ignored the
    JSON instruction — a small model's usual failure — rather than discarding
    a verdict that is plainly in the text.
    """
    try:
        payload = _json_payload(text, "{")
    except ValueError:
        match = re.search(r"wrong\w*\D{0,20}?(\d+(?:\.\d+)?)", text or "", re.IGNORECASE)
        if not match:
            raise ValueError(f"no wrongness score in the answer: {text[:200]!r}")
        payload = {"wrongness": float(match.group(1)), "reason": (text or "").strip()[:500]}
    if not isinstance(payload, dict) or "wrongness" not in payload:
        raise ValueError(f"no wrongness score in the answer: {text[:200]!r}")
    score = float(payload["wrongness"])
    # Asked for 0–100; a model that answered on 0–1 meant the same thing.
    if 0 < score <= 1 and not float(score).is_integer():
        score *= 100
    issues = {}
    for key in ("missing", "wrong", "loose"):
        try:
            issues[key] = max(0, int(payload.get(key) or 0))
        except (TypeError, ValueError):
            pass
    return {
        "wrongness": min(max(score, 0.0), 100.0) / 100.0,
        "reason": str(payload.get("reason") or "").strip()[:1000],
        "issues": issues,
    }


def _class_lookup(class_names) -> dict[str, int]:
    lookup = {}
    for class_id, name in enumerate(class_names):
        for variant in (name, name.replace("_", " "), name.replace("-", " ")):
            lookup.setdefault(variant.strip().lower(), class_id)
    return lookup


#: A grounding answer that says, in words, that there is nothing to box.
_NOTHING_FOUND = re.compile(
    r"\b(?:no|not|none|nothing|zero|cannot|can't|couldn't|didn't)\b", re.IGNORECASE)


def parse_detections(text: str, class_names, width: int, height: int,
                     convention: str = "pixels") -> list[dict]:
    """Label objects (``txt_format``'s shape) from a grounding answer.

    ``convention`` is a :data:`GROUNDING` value. For ``pixels``,
    ``width``/``height`` are the pixel size of the image the model was shown;
    ``yx1000`` needs neither. Boxes come back normalized to the frame. A label
    the dataset has no class for is dropped — it is not something the label
    file can say — and so is a box with no area.
    """
    if "[" not in (text or "") and "{" not in (text or "") and _NOTHING_FOUND.search(text or ""):
        # Gemma answers an empty frame in prose ("I did not find any bounding
        # box detections for gun.") rather than the [] it was asked for.
        return []
    payload = _json_payload(text, "[")
    if isinstance(payload, dict):
        payload = [payload]
    lookup = _class_lookup(class_names)
    objects = []
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        box = (entry.get("bbox_2d") or entry.get("box_2d") or entry.get("bbox")
               or entry.get("box"))
        label = str(entry.get("label") or "").strip().lower()
        class_id = lookup.get(label)
        if class_id is None and label.endswith("s"):
            class_id = lookup.get(label[:-1])
        if class_id is None or not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            if convention == "yx1000":
                y0, x0, y1, x1 = (float(v) for v in box)
                scale_x = scale_y = 1000.0
            else:
                x0, y0, x1, y1 = (float(v) for v in box)
                scale_x, scale_y = width, height
        except (TypeError, ValueError):
            continue
        x0, x1 = sorted((min(max(x0 / scale_x, 0.0), 1.0), min(max(x1 / scale_x, 0.0), 1.0)))
        y0, y1 = sorted((min(max(y0 / scale_y, 0.0), 1.0), min(max(y1 / scale_y, 0.0), 1.0)))
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            continue
        objects.append({"class_id": class_id,
                        "bbox": ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0),
                        "polygon": None})
    return objects


def qwen_size(width: int, height: int) -> tuple[int, int]:
    """A size near ``width x height`` that Qwen's processor will not resize again."""
    factor = _QWEN_FACTOR
    w = max(factor, round(width / factor) * factor)
    h = max(factor, round(height / factor) * factor)
    if w * h > _QWEN_MAX_PIXELS:
        beta = math.sqrt(width * height / _QWEN_MAX_PIXELS)
        w = max(factor, math.floor(width / beta / factor) * factor)
        h = max(factor, math.floor(height / beta / factor) * factor)
    elif w * h < _QWEN_MIN_PIXELS:
        beta = math.sqrt(_QWEN_MIN_PIXELS / (width * height))
        w = math.ceil(width * beta / factor) * factor
        h = math.ceil(height * beta / factor) * factor
    return w, h


# ------------------------------------------------------------- annotation tags
def tag_specs(dataset, labels_dir) -> list[dict]:
    """The annotation tags these labels were answered against.

    The sidecar's own ``tags`` list first -- it is what the annotator was
    actually asked -- with the classes each tag is tied to filled in from the
    dataset's tag sets, which older sidecars do not record.
    """
    from training.services import tag_analytics

    declared = {spec["name"]: spec for spec in datasets_svc.dataset_tag_specs(dataset)}
    document = tag_analytics.load_tag_document(labels_dir) if labels_dir else None
    specs = list((document or {}).get("tags") or declared.values())
    out = []
    for spec in specs:
        name = str(spec.get("name") or "").strip()
        if not name:
            continue
        merged = {**declared.get(name, {}), **spec}
        merged["classes"] = list(spec.get("classes") or declared.get(name, {}).get("classes") or [])
        merged["scope"] = "frame" if merged.get("scope") == "frame" else "region"
        out.append(merged)
    return out


def _question(spec: dict) -> str:
    widget = spec.get("widget")
    choices = ", ".join(f'"{c}"' for c in spec.get("choices") or [])
    if widget in MULTI_WIDGETS:
        kind = f"a JSON list of any of: {choices}" if choices else "a JSON list"
    elif widget in SINGLE_WIDGETS:
        kind = f"exactly one of: {choices}"
    elif widget == "rating":
        kind = f"an integer from 1 to {int(spec.get('max_rating') or 5)}"
    else:
        kind = "a short free-text answer"
    return f'- "{spec["name"]}": {kind}'


def _box_tag_specs(specs, class_name: str) -> list[dict]:
    """Box-wide tags asked about a box of this class (all of them if untied)."""
    return [spec for spec in specs if spec["scope"] == "region"
            and (not spec["classes"] or class_name in spec["classes"])]


def _tag_section(specs, shapes) -> str:
    frame = [spec for spec in specs if spec["scope"] == "frame"]
    boxed = [(number, _box_tag_specs(specs, shape["class_name"]))
             for number, shape in enumerate(shapes[:MAX_TAGGED_BOXES], start=1)]
    boxed = [(number, asked) for number, asked in boxed if asked]
    if not frame and not boxed:
        return ""
    parts = ["\nThe annotator also answered some questions (tags) about this image. "
             "Answer them yourself, from what you see. The tag names may be in "
             "another language; interpret them sensibly."]
    if frame:
        parts.append("Questions about the whole image (put them in \"frame_tags\"):")
        parts += [_question(spec) for spec in frame]
    if boxed:
        parts.append("Questions about individual boxes, by the number in their caption "
                     "(put them in \"box_tags\", keyed by the box number):")
        by_signature: dict[tuple, list[int]] = {}
        for number, asked in boxed:
            by_signature.setdefault(tuple(spec["name"] for spec in asked), []).append(number)
        lookup = {spec["name"]: spec for spec in specs}
        for names, numbers in by_signature.items():
            parts.append(f"For box(es) {', '.join(map(str, numbers))}:")
            parts += [_question(lookup[name]) for name in names]
    return "\n".join(parts) + "\n"


def tag_budget(specs, shapes) -> int:
    frame = sum(1 for spec in specs if spec["scope"] == "frame")
    boxes = sum(len(_box_tag_specs(specs, shape["class_name"]))
                for shape in shapes[:MAX_TAGGED_BOXES])
    return (frame + boxes) * VERIFY_TOKENS_PER_ANSWER


def normalize_tag_answer(spec: dict, raw):
    """One VLM tag answer in the sidecar's own type for that widget, or None.

    Lists for the list widgets (matched case-insensitively onto the declared
    choices, unknown ones dropped), an int for a rating, a string for text --
    so it compares with the annotator's answer like for like.
    """
    widget = spec.get("widget")
    if raw is None:
        return None
    if widget in MULTI_WIDGETS or widget in SINGLE_WIDGETS:
        values = raw if isinstance(raw, (list, tuple)) else re.split(r"\s*,\s*", str(raw))
        choices = {str(c).strip().lower(): c for c in spec.get("choices") or []}
        picked = []
        for value in values:
            key = str(value).strip().lower()
            if not key:
                continue
            match = choices.get(key) if choices else str(value).strip()
            if match is not None and match not in picked:
                picked.append(match)
        if widget in SINGLE_WIDGETS:
            picked = picked[:1]
        return picked
    if widget == "rating":
        try:
            value = int(round(float(raw[0] if isinstance(raw, (list, tuple)) else raw)))
        except (TypeError, ValueError, IndexError):
            return None
        return min(max(value, 1), int(spec.get("max_rating") or 5))
    text = ", ".join(map(str, raw)) if isinstance(raw, (list, tuple)) else str(raw)
    return text.strip()[:300] or None


def parse_tag_answers(payload: dict, specs, shapes) -> dict:
    """``{"frame": {tag: answer}, "boxes": {"<label row>": {tag: answer}}}``.

    Box numbers in the answer are the 1-based captions drawn on the image,
    which follow the label file's row order -- so box ``n`` is row ``n - 1``,
    the same row the match table and the annotator's sidecar index.
    """
    lookup = {spec["name"]: spec for spec in specs}
    frame = {}
    for name, raw in (payload.get("frame_tags") or {}).items():
        spec = lookup.get(name)
        if spec is not None and spec["scope"] == "frame":
            answer = normalize_tag_answer(spec, raw)
            if answer is not None:
                frame[name] = answer
    boxes = {}
    raw_boxes = payload.get("box_tags") or {}
    if isinstance(raw_boxes, list):
        raw_boxes = {str(entry.get("box")): entry.get("tags") or {}
                     for entry in raw_boxes if isinstance(entry, dict)}
    for key, answers in raw_boxes.items():
        match = re.search(r"\d+", str(key))
        if not match or not isinstance(answers, dict):
            continue
        row = int(match.group()) - 1
        if not 0 <= row < min(len(shapes), MAX_TAGGED_BOXES):
            continue
        allowed = {spec["name"] for spec in _box_tag_specs(specs, shapes[row]["class_name"])}
        out = {}
        for name, raw in answers.items():
            if name in allowed:
                answer = normalize_tag_answer(lookup[name], raw)
                if answer is not None:
                    out[name] = answer
        if out:
            boxes[str(row)] = out
    return {"frame": frame, "boxes": boxes}


# ------------------------------------------------------------------ prompts
def verify_prompt(class_names, shapes, specs=()) -> str:
    counts: dict[str, int] = {}
    for shape in shapes:
        counts[shape["class_name"]] = counts.get(shape["class_name"], 0) + 1
    drawn = (", ".join(f"{n} × {name}" for name, n in sorted(counts.items()))
             if counts else "no boxes at all")
    tags = _tag_section(list(specs), shapes)
    extra = (', "frame_tags": {<tag>: <answer>}, "box_tags": {"<box number>": '
             '{<tag>: <answer>}}' if tags else "")
    return (
        "You are auditing a human annotator's bounding-box labels for an object "
        "detection dataset. The coloured boxes drawn on this image are the "
        "annotator's labels, each captioned with its number and class name.\n"
        f"Classes that must be labelled: {', '.join(class_names) or 'unknown'}.\n"
        f"The annotator drew: {drawn}.\n"
        "Check the image carefully for: (1) MISSING — a visible object of one of "
        "those classes with no box; (2) WRONG — a box on something that is not "
        "its class, or on nothing; (3) LOOSE — a box on the right object but "
        "badly placed or sized.\n"
        "Then rate how wrong the boxes are, from 0 (perfect) to 100 "
        "(entirely wrong).\n"
        + tags +
        "Answer with ONLY this JSON object and nothing else:\n"
        '{"wrongness": <0-100>, "missing": <count>, "wrong": <count>, '
        '"loose": <count>, "reason": "<one short sentence>"' + extra + "}"
    )


def reannotate_prompt(class_names, convention: str = "pixels") -> str:
    if convention == "yx1000":
        return (
            "Detect every visible instance of these object classes in the image: "
            f"{', '.join(class_names)}.\n"
            "Output ONLY a JSON list, one entry per object, in the form "
            '[{"box_2d": [ymin, xmin, ymax, xmax], "label": "<class>"}], with '
            "coordinates normalized to 0-1000 and exactly those class names. "
            "Include small, partly hidden and distant objects. "
            "If there are none, output []."
        )
    return (
        "Detect every visible instance of these object classes in the image: "
        f"{', '.join(class_names)}.\n"
        "Output ONLY a JSON list, one entry per object, in the form "
        '[{"bbox_2d": [x1, y1, x2, y2], "label": "<class>"}], using pixel '
        "coordinates of this image and exactly those class names. "
        "Include small, partly hidden and distant objects. "
        "If there are none, output []."
    )


# ---------------------------------------------------------------- the work
def _context(review: VlmLabelReview):
    """``(image path, images dir, label dir, label file, class names)``."""
    from training.services import tag_images

    try:
        image, images_dir = tag_images.image_path(review.dataset.name, review.image)
    except FileNotFoundError as exc:
        raise ReviewError(str(exc)) from exc
    directory, label_file = label_location(Path(review.labels_dir), image, images_dir)
    classes = dataset_runner.read_classes(dataset_runner.dataset_dir(review.dataset.name))
    if not classes:
        raise ReviewError(f"{review.dataset.name} has no classes.txt to name the classes by")
    return image, images_dir, directory, label_file, classes


def _scratch(review: VlmLabelReview, purpose: str) -> Path:
    scratch = dataset_runner.scratch_dir()
    scratch.mkdir(parents=True, exist_ok=True)
    return scratch / f"label_review_{review.pk}_{purpose}.jpg"


#: How long a batch waits for a backend that dropped the connection (crashed or
#: restarted) to come back -- long enough for a 31B model to reload.
BACKEND_RETRY_SECONDS = 240
_RETRY_PAUSE = 5


def _infer(image_path: str, config: dict, prompt: str) -> dict:
    """``backend.infer``, riding out a backend restart instead of failing on it.

    A refused or dropped connection means the container is down or coming
    back up (its restart policy brings it back); without this, every frame
    left in a batch fails in the seconds that takes. Other errors -- a 4xx/5xx
    the backend answered with -- are about this frame and are raised at once.
    """
    import requests

    deadline = time.monotonic() + BACKEND_RETRY_SECONDS
    while True:
        try:
            return backend.infer(image_path, config, prompt)
        except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError):
            if time.monotonic() >= deadline:
                raise
            logger.warning("VLM backend unreachable; retrying in %ss", _RETRY_PAUSE)
            time.sleep(_RETRY_PAUSE)


def _config(model: VlmModel, max_tokens: int) -> dict:
    config = model.config()
    config["max_new_tokens"] = max(int(config.get("max_new_tokens") or 0), max_tokens)
    return config


def verify(review: VlmLabelReview, model: VlmModel) -> VlmLabelReview:
    """Ask ``model`` how wrong one image's labels are, and record the answer."""
    review.verify_status = VlmLabelReview.RUNNING
    review.verify_error = ""
    review.save(update_fields=["verify_status", "verify_error", "updated_at"])
    try:
        image, _images_dir, _directory, label_file, classes = _context(review)
        text = read_labels(label_file)
        shapes = shapes_from_text(text, classes)
        specs = tag_specs(review.dataset, review.labels_dir)
        # Numbered captions, so a box-tag answer can name the box it is about.
        numbered = [{**shape, "class_name": f"{number} {shape['class_name']}"}
                    for number, shape in enumerate(shapes, start=1)]
        staged = _scratch(review, "verify")
        staged.write_bytes(label_render.render(image, numbered))
        answer = _infer(
            str(staged), _config(model, VERIFY_MAX_TOKENS + tag_budget(specs, shapes)),
            verify_prompt(classes, shapes, specs))
        review.verify_text = answer.get("text", "")
        verdict = parse_verdict(review.verify_text)
        try:
            payload = _json_payload(review.verify_text, "{")
        except ValueError:
            payload = {}
        tags = (parse_tag_answers(payload, specs, shapes) if isinstance(payload, dict)
                else {"frame": {}, "boxes": {}})
    except Exception as exc:  # noqa: BLE001 - one bad frame must not stop the batch
        review.verify_status = VlmLabelReview.ERROR
        review.verify_error = str(exc)[:2000]
        review.save(update_fields=["verify_status", "verify_error", "verify_text", "updated_at"])
        return review

    review.vlm_model = model
    review.model_label_snapshot = model.name
    review.wrongness = verdict["wrongness"]
    review.verdict = verdict["reason"]
    review.issues = verdict["issues"]
    review.tag_answers = {**tags, "asked": bool(specs)}
    review.verified_labels_hash = labels_hash(text)
    review.verified_at = timezone.now()
    review.verify_status = VlmLabelReview.OK
    review.save()
    return review


def reannotate(review: VlmLabelReview, model: VlmModel) -> VlmLabelReview:
    """Replace one image's label file with ``model``'s own boxes."""
    import cv2

    review.reannotate_status = VlmLabelReview.RUNNING
    review.reannotate_error = ""
    review.save(update_fields=["reannotate_status", "reannotate_error", "updated_at"])
    try:
        if model.family not in GROUNDING_FAMILIES:
            raise ReviewError(f"{model.name} cannot output boxes — re-annotation needs a "
                              "Qwen2.5-VL or Gemma 4 model")
        convention = GROUNDING[model.family]
        image, _images_dir, directory, label_file, classes = _context(review)
        frame = cv2.imread(str(image))
        if frame is None:
            raise ReviewError(f"could not decode {image.name}")
        height, width = frame.shape[:2]
        # Qwen gets a frame its processor will not resize again (see the
        # module docstring); Gemma's 0-1000 grid is resolution-free.
        fed_w, fed_h = qwen_size(width, height) if convention == "pixels" else (width, height)
        staged = _scratch(review, "ground")
        fed = (cv2.resize(frame, (fed_w, fed_h), interpolation=cv2.INTER_AREA)
               if (fed_w, fed_h) != (width, height) else frame)
        if not cv2.imwrite(str(staged), fed, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
            raise ReviewError(f"could not stage {image.name} for the backend")
        answer = _infer(str(staged), _config(model, REANNOTATE_MAX_TOKENS),
                               reannotate_prompt(classes, convention))
        review.reannotate_text = answer.get("text", "")
        objects = parse_detections(review.reannotate_text, classes, fed_w, fed_h, convention)

        current = read_labels(label_file)
        if review.reannotated_at is None:
            review.original_labels = current
            review.had_label_file = label_file is not None
        # Keep the file's own dialect: the app's sync writes a "width height"
        # header, a plain YOLO export has none, and the trainer reads both.
        has_header = current is not None and txt_format.parse_label_text(current)[0] > 0
        if has_header or (current is None and _directory_uses_header(directory)):
            body = txt_format.objects_to_text(width, height, objects)
        else:
            body = "".join(txt_format.objects_to_text(0, 0, objects).splitlines(True)[1:])
        target = label_file or new_label_path(directory, image.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - recorded on the row, shown on the page
        review.reannotate_status = VlmLabelReview.ERROR
        review.reannotate_error = str(exc)[:2000]
        review.save(update_fields=["reannotate_status", "reannotate_error",
                                   "reannotate_text", "updated_at"])
        return review

    review.vlm_model = review.vlm_model or model
    review.new_labels = body
    review.reannotated_at = timezone.now()
    review.reannotate_status = VlmLabelReview.OK
    review.save()
    return review


def _directory_uses_header(directory: Path) -> bool:
    for sibling in directory.glob("*.txt"):
        if sibling.name == "classes.txt":
            continue
        try:
            return txt_format.parse_label_text(sibling.read_text(encoding="utf-8"))[0] > 0
        except (OSError, ValueError, UnicodeDecodeError):
            return False
    return False


def revert(review: VlmLabelReview) -> VlmLabelReview:
    """Put the annotator's own label file back, as it was before re-annotation."""
    from training.services import tag_images

    if review.reannotated_at is None:
        raise ReviewError("this image was never re-annotated")
    try:
        image, images_dir = tag_images.image_path(review.dataset.name, review.image)
    except FileNotFoundError as exc:
        raise ReviewError(str(exc)) from exc
    directory, label_file = label_location(Path(review.labels_dir), image, images_dir)
    if review.had_label_file:
        target = label_file or new_label_path(directory, image.name)
        target.write_text(review.original_labels or "", encoding="utf-8")
    elif label_file is not None:
        label_file.unlink()
    review.reannotated_at = None
    review.reannotate_status = ""
    review.new_labels = ""
    review.original_labels = None
    review.save()
    return review


# --------------------------------------------------------------- read side
def reviews_by_image(labels_dir, images) -> dict[str, VlmLabelReview]:
    if labels_dir is None:
        return {}
    rows = VlmLabelReview.objects.filter(labels_dir=str(labels_dir), image__in=list(images))
    return {row.image: row for row in rows}


def reannotated_images(labels_dir) -> dict[str, VlmLabelReview]:
    if labels_dir is None:
        return {}
    rows = VlmLabelReview.objects.filter(labels_dir=str(labels_dir),
                                         reannotated_at__isnull=False)
    return {row.image: row for row in rows}


def summary(review: VlmLabelReview | None) -> dict | None:
    """What the page shows about one image's review."""
    if review is None:
        return None
    return {
        "verify_status": review.verify_status,
        "wrongness": review.wrongness,
        "verdict": review.verdict,
        "issues": review.issues or {},
        "verify_error": review.verify_error,
        "model": review.model_label_snapshot,
        "reannotate_status": review.reannotate_status,
        "reannotate_error": review.reannotate_error,
        "reannotated": review.reannotated_at is not None,
        "reannotated_at": review.reannotated_at.isoformat() if review.reannotated_at else None,
        "version": int(review.updated_at.timestamp()) if review.updated_at else 0,
        "tags": _scored_tag_answers(review),
    }


def _scored_tag_answers(review: VlmLabelReview) -> dict | None:
    """The VLM's tag answers, if they still describe the boxes the page shows.

    Box answers are keyed by label-file row. The page keeps showing the rows
    the eval was scored on, so answers given on a re-annotated file (other
    rows) are kept for the frame but not attached to those boxes.
    """
    answers = review.tag_answers or {}
    if not answers.get("asked"):
        return None
    boxes = answers.get("boxes") or {}
    if review.reannotated_at is not None and \
            review.verified_labels_hash != labels_hash(review.original_labels):
        boxes = {}
    return {"frame": answers.get("frame") or {}, "boxes": boxes}
