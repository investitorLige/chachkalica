"""Where each ground-truth box sits, and how big it was to the model.

Box size read off the label file answers "how big is this pistol in the
frame". Whether a detector can find it depends on something else: how many
pixels the model was *given*, which the eval's resize, tiling or person crop
decides. And for a weapon, where it sits relative to the person holding it is
often what separates a find from a miss. This module measures both, per
ground-truth box, from what an eval already recorded:

* **effective size** -- the box in model-input pixels, through the view the
  model saw it in (``frames.views`` in a version 4 match table, written by
  ``friendy_chachkalica/input_geometry.py``);
* **layout** -- shape, distance to the frame edge, distance from the centre,
  overlap with other labelled boxes (version 4 ground-truth corners);
* **person relations** -- the box against the person the box-measures pass
  attributed it to: relative size, height on the body, distance from the body;
* **hand relations** -- the box against the people's wrists (box measures
  version 4 joints): distance to the nearest wrist, whether a wrist is on it,
  how extended that arm is, and how ambiguous the hand is.

Every measure is a property of the *ground truth and the frame*, never of the
evaluated model's predictions, so it can explain a miss without being caused
by one. The people and joints come from the person detector / posture engine
of the measures pass, not from the model under test.

Nothing here is a verdict. Touching the frame edge is a proxy for truncation,
not proof of it; the nearest wrist is a proxy for the hand holding the weapon,
not proof of it. Values are left *unmeasured* -- never zero -- wherever the
inputs are missing or unreliable, and the absent cases that are observations
("no person in this frame") get buckets of their own.

Pure numpy and no Django: :mod:`training.services.tag_analytics` turns the
returned measures into tags.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: The posture engine's (COCO) joint indices this module reads.
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12
#: (shoulder, elbow, wrist, hip) per arm, left then right.
ARMS = ((L_SHOULDER, L_ELBOW, L_WRIST, L_HIP), (R_SHOULDER, R_ELBOW, R_WRIST, R_HIP))

#: Joint confidence below which a joint is treated as unseen. Pinned to
#: ``onnx_infer/arch/rtmo.py::KPT_SCORE_MIN``, the threshold the posture angles
#: are computed with, so "visible" means one thing across every pose measure.
KPT_SCORE_MIN = 0.3

#: A box whose best view holds less than this share of it was, for practical
#: purposes, not shown to the model: a person crop that clipped the weapon off,
#: or a frame with no crops at all.
MIN_VIEW_COVERAGE = 0.5

#: A box edge within this many pixels of the frame edge counts as touching it.
#: Labels are drawn by hand and rounded; one pixel is the honest tolerance.
EDGE_TOUCH_PX = 1.0

#: "Near the box", for a wrist: within this share of the box's long side of
#: its border. A quarter is roughly a hand's width around a pistol.
HAND_NEAR = 0.25
#: The wider ring a wrist is counted in for "hands nearby".
HANDS_NEARBY = 0.5
#: Added to both distances in the hand-ambiguity ratio so that two wrists
#: both *on* the box read as fully ambiguous rather than 0/0.
AMBIGUITY_EPS = 0.05

NO_PERSON = "(no person)"
NO_VIEW = "(not shown to the model)"
NO_WRIST = "(no visible wrist)"

HAND_CONTACT_CHOICES = ("wrist on box", "wrist beside box", "no wrist near")
EDGE_CHOICES = ("touches edge", "clear of edge")

#: Feature version, recorded on the page: bumped whenever a definition here
#: changes, so a curve drawn before and after is never silently compared.
VERSION = 1


@dataclass
class Measure:
    """One per-box measure, ready to become a tag."""

    key: str                  #: tag name, ``auto:...``
    label: str
    unit: str                 #: what the number is, shown under the tag
    detail: str               #: one-sentence definition and its limits
    values: np.ndarray        #: (num_gt,) floats, or object array for categorical
    valid: np.ndarray         #: (num_gt,) measured
    kind: str = "numeric"     #: or "categorical"
    choices: tuple = ()
    absent: np.ndarray | None = None
    absent_label: str = ""
    x_format: str = ""
    log: bool = False
    group: str = ""


@dataclass
class Unavailable:
    """A measure this eval cannot produce, and what would fix it."""

    key: str
    label: str
    group: str
    why: str


@dataclass
class GeometryResult:
    measures: list[Measure] = field(default_factory=list)
    unavailable: list[Unavailable] = field(default_factory=list)


# --------------------------------------------------------------------------
# helpers


def _areas(boxes: np.ndarray) -> np.ndarray:
    return np.clip(boxes[..., 2] - boxes[..., 0], 0, None) * \
        np.clip(boxes[..., 3] - boxes[..., 1], 0, None)


def _intersections(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``(len(a), len(b))`` intersection areas of two xyxy sets."""
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    return np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)


def _point_box_distance(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """``(len(boxes), len(points))`` distance from each point to each box, 0 inside."""
    dx = np.maximum.reduce([boxes[:, None, 0] - points[None, :, 0],
                            np.zeros((len(boxes), len(points))),
                            points[None, :, 0] - boxes[:, None, 2]])
    dy = np.maximum.reduce([boxes[:, None, 1] - points[None, :, 1],
                            np.zeros((len(boxes), len(points))),
                            points[None, :, 1] - boxes[:, None, 3]])
    return np.hypot(dx, dy)


def _box_gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``(len(a), len(b))`` shortest distance between two box sets, 0 overlapping."""
    dx = np.maximum(0.0, np.maximum(b[None, :, 0] - a[:, None, 2], a[:, None, 0] - b[None, :, 2]))
    dy = np.maximum(0.0, np.maximum(b[None, :, 1] - a[:, None, 3], a[:, None, 1] - b[None, :, 3]))
    return np.hypot(dx, dy)


def _by_image(image: np.ndarray, count: int) -> list[np.ndarray]:
    """Row positions per image, for per-frame loops that stay vectorized inside."""
    order = np.argsort(image, kind="stable")
    bounds = np.searchsorted(image[order], np.arange(count + 1))
    return [order[bounds[i]:bounds[i + 1]] for i in range(count)]


def gt_pixels(gt_box: np.ndarray, gt_image: np.ndarray, frame_w: np.ndarray,
              frame_h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ground-truth corners in pixels, and which boxes have a usable frame size."""
    if not gt_box.size:
        return np.zeros((0, 4)), np.zeros(0, dtype=bool)
    w = frame_w[gt_image]
    h = frame_h[gt_image]
    valid = (w > 0) & (h > 0) & (gt_box[:, 0] >= 0)
    scale = np.stack([w, h, w, h], axis=1)
    return gt_box * scale, valid


# --------------------------------------------------------------------------
# effective size


def effective_size(boxes_px: np.ndarray, valid: np.ndarray, gt_image: np.ndarray,
                   views: list | None) -> dict:
    """Each box through the view that held most of it.

    The view is chosen by containment, ties to the larger scale -- the crop or
    tile in which the model had the best look at the object. Returns the
    effective width/height, the chosen view's coverage of the box, and which
    boxes no view held at least :data:`MIN_VIEW_COVERAGE` of.
    """
    n = boxes_px.shape[0]
    width = np.zeros(n)
    height = np.zeros(n)
    coverage = np.zeros(n)
    measured = np.zeros(n, dtype=bool)
    unseen = np.zeros(n, dtype=bool)
    if views is None or n == 0:
        return {"width": width, "height": height, "coverage": coverage,
                "valid": measured, "unseen": unseen}

    box_w = boxes_px[:, 2] - boxes_px[:, 0]
    box_h = boxes_px[:, 3] - boxes_px[:, 1]
    sized = valid & (box_w > 0) & (box_h > 0)
    for image, rows in enumerate(_by_image(gt_image, len(views))):
        rows = rows[sized[rows]]
        if not rows.size:
            continue
        frame_views = views[image]
        if frame_views is None:
            continue
        if not len(frame_views):
            unseen[rows] = True
            continue
        regions = frame_views[:, :4]
        contain = _intersections(boxes_px[rows], regions) / _areas(boxes_px[rows])[:, None]
        # Containment first (to a millionth, so float noise never decides),
        # then the view's linear scale.
        linear = np.sqrt(np.clip(frame_views[:, 4] * frame_views[:, 5], 0, None))
        rank = np.round(contain, 6) * 1e6 + linear[None, :] / (1.0 + linear.max())
        best = np.argmax(rank, axis=1)
        held = contain[np.arange(rows.size), best]
        coverage[rows] = held
        shown = held >= MIN_VIEW_COVERAGE
        unseen[rows[~shown]] = True
        keep = rows[shown]
        width[keep] = box_w[keep] * frame_views[best[shown], 4]
        height[keep] = box_h[keep] * frame_views[best[shown], 5]
        measured[keep] = True
    return {"width": width, "height": height, "coverage": coverage,
            "valid": measured, "unseen": unseen}


# --------------------------------------------------------------------------
# layout


def layout(boxes_px: np.ndarray, valid: np.ndarray, gt_image: np.ndarray, gt_class: np.ndarray,
           frame_w: np.ndarray, frame_h: np.ndarray, person_class_ids: set,
           num_images: int) -> dict:
    """Shape, edge, centre and overlap measures per box."""
    n = boxes_px.shape[0]
    w = boxes_px[:, 2] - boxes_px[:, 0]
    h = boxes_px[:, 3] - boxes_px[:, 1]
    sized = valid & (w > 0) & (h > 0)
    safe_w, safe_h = np.where(sized, w, 1.0), np.where(sized, h, 1.0)

    aspect = np.maximum(safe_w, safe_h) / np.minimum(safe_w, safe_h)

    fw = frame_w[gt_image] if n else np.zeros(0)
    fh = frame_h[gt_image] if n else np.zeros(0)
    edge = np.min(np.stack([boxes_px[:, 0], boxes_px[:, 1],
                            fw - boxes_px[:, 2], fh - boxes_px[:, 3]], axis=1), axis=1) \
        if n else np.zeros(0)
    edge = np.clip(edge, 0.0, None)
    clearance = edge / np.sqrt(safe_w * safe_h)
    touches = np.array([EDGE_CHOICES[0] if value <= EDGE_TOUCH_PX else EDGE_CHOICES[1]
                        for value in edge], dtype=object)

    cx = (boxes_px[:, 0] + boxes_px[:, 2]) / 2
    cy = (boxes_px[:, 1] + boxes_px[:, 3]) / 2
    half_diagonal = np.hypot(np.where(fw > 0, fw, 1), np.where(fh > 0, fh, 1)) / 2
    off_centre = np.hypot(cx - fw / 2, cy - fh / 2) / half_diagonal

    is_person = np.isin(gt_class, list(person_class_ids)) if n else np.zeros(0, dtype=bool)
    object_iou = np.zeros(n)
    person_overlap = np.zeros(n)
    has_people = np.zeros(n, dtype=bool)
    for rows in _by_image(gt_image, num_images):
        rows = rows[sized[rows]]
        if rows.size < 1:
            continue
        frame_boxes = boxes_px[rows]
        inter = _intersections(frame_boxes, frame_boxes)
        area = _areas(frame_boxes)
        union = area[:, None] + area[None, :] - inter
        iou = np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)
        np.fill_diagonal(iou, 0.0)
        frame_person = is_person[rows]
        objects = ~frame_person
        if objects.sum() > 1:
            object_iou[rows] = np.where(objects[None, :], iou, 0.0).max(axis=1)
        if frame_person.any():
            # Intersection over the box's own area: a pistol wholly inside a
            # labelled person is 1.0 however small it is beside them.
            own = inter / np.where(area > 0, area, 1)[:, None]
            np.fill_diagonal(own, 0.0)
            person_overlap[rows] = np.where(frame_person[None, :], own, 0.0).max(axis=1)
            has_people[rows] = True
    return {"sized": sized, "aspect": aspect, "edge_px": edge, "clearance": clearance,
            "touches": touches, "off_centre": off_centre, "object_iou": object_iou,
            "person_overlap": person_overlap, "has_people": has_people,
            "is_person": is_person}


# --------------------------------------------------------------------------
# people and hands


@dataclass
class People:
    """The measures pass's people in pixels, grouped by image."""

    box: np.ndarray            #: (P, 4) pixels
    joints: np.ndarray | None  #: (P, 17, 3) pixels + confidence, NaN unseen
    by_image: list             #: image -> person positions


def people_in_pixels(persons, frame_w: np.ndarray, frame_h: np.ndarray,
                     num_images: int) -> People | None:
    if persons is None or not persons.count:
        return None
    w = frame_w[persons.image]
    h = frame_h[persons.image]
    box = persons.box * np.stack([w, h, w, h], axis=1)
    joints = None
    if persons.joints is not None and persons.joints.shape[0] == persons.count:
        joints = persons.joints.copy()
        joints[:, :, 0] *= w[:, None]
        joints[:, :, 1] *= h[:, None]
    return People(box=box, joints=joints, by_image=_by_image(persons.image, num_images))


def person_relations(boxes_px: np.ndarray, sized: np.ndarray, is_person: np.ndarray,
                     gt_image: np.ndarray, gt_person: np.ndarray, people: People) -> dict:
    """The box against its owner, and against the nearest person."""
    n = boxes_px.shape[0]
    out = {name: np.zeros(n) for name in
           ("size_ratio", "height_on", "side_on", "distance", "inside", "crowding")}
    owned = np.zeros(n, dtype=bool)
    near = np.zeros(n, dtype=bool)
    nobody = np.zeros(n, dtype=bool)
    subject = sized & ~is_person

    person_area = _areas(people.box)
    person_iou_max = np.zeros(people.box.shape[0])
    for members in people.by_image:
        if members.size > 1:
            frame_people = people.box[members]
            inter = _intersections(frame_people, frame_people)
            area = person_area[members]
            union = area[:, None] + area[None, :] - inter
            iou = np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)
            np.fill_diagonal(iou, 0.0)
            person_iou_max[members] = iou.max(axis=1)

    rows_all = np.nonzero(subject)[0]
    for row in rows_all:
        members = people.by_image[int(gt_image[row])] if int(gt_image[row]) < len(people.by_image) \
            else np.zeros(0, dtype=np.int64)
        box = boxes_px[row]
        if not members.size:
            nobody[row] = True
            continue
        frame_people = people.box[members]
        gap = _box_gap(box[None, :], frame_people)[0]
        heights = np.clip(frame_people[:, 3] - frame_people[:, 1], 1e-6, None)
        inside = _intersections(box[None, :], frame_people)[0] / max(_areas(box[None, :])[0], 1e-9)
        # Nearest by gap relative to that person's height; among people the box
        # overlaps (gap 0), the one holding most of it.
        nearest = int(np.lexsort((-inside, gap / heights))[0])
        out["distance"][row] = gap[nearest] / heights[nearest]
        out["inside"][row] = inside[nearest]
        near[row] = True

        owner = int(gt_person[row])
        if owner < 0:
            continue
        person = people.box[owner]
        pw, ph = person[2] - person[0], person[3] - person[1]
        if pw <= 0 or ph <= 0:
            continue
        bw, bh = box[2] - box[0], box[3] - box[1]
        out["size_ratio"][row] = np.sqrt((bw * bh) / (pw * ph))
        out["height_on"][row] = ((box[1] + box[3]) / 2 - person[1]) / ph
        out["side_on"][row] = abs((box[0] + box[2]) / 2 - (person[0] + person[2]) / 2) / (pw / 2)
        out["crowding"][row] = person_iou_max[owner]
        owned[row] = True
    out["owned"] = owned
    out["near"] = near
    out["nobody"] = nobody
    out["subject"] = subject
    out["person_crowding"] = person_iou_max
    return out


def _visible(joint: np.ndarray) -> bool:
    return bool(np.isfinite(joint).all() and joint[2] >= KPT_SCORE_MIN)


def _angle(a: np.ndarray, vertex: np.ndarray, b: np.ndarray) -> float | None:
    u, v = a[:2] - vertex[:2], b[:2] - vertex[:2]
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    if norm <= 0:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / norm, -1.0, 1.0))))


def _torso(joints: np.ndarray) -> tuple[np.ndarray | None, float | None]:
    """Torso centre and length (mid-shoulder to mid-hip), or ``None`` unseen."""
    shoulders = [joints[i] for i in (L_SHOULDER, R_SHOULDER) if _visible(joints[i])]
    hips = [joints[i] for i in (L_HIP, R_HIP) if _visible(joints[i])]
    if not shoulders or not hips:
        return None, None
    top = np.mean([j[:2] for j in shoulders], axis=0)
    bottom = np.mean([j[:2] for j in hips], axis=0)
    length = float(np.linalg.norm(bottom - top))
    if length <= 0:
        return None, None
    return (top + bottom) / 2, length


def hand_relations(boxes_px: np.ndarray, subject: np.ndarray, gt_image: np.ndarray,
                   gt_person: np.ndarray, people: People) -> dict:
    """The box against every visible wrist in its frame.

    Distances are normalized by the wrist owner's box long side, so a 40-pixel
    gap means the same on a near person as a far one.
    """
    n = boxes_px.shape[0]
    names = ("wrist_edge", "wrist_centre", "wrist_conf", "hands_nearby", "extension",
             "elbow", "wrist_height", "ambiguity", "torso_distance")
    out = {name: np.zeros(n) for name in names}
    ok = {name: np.zeros(n, dtype=bool) for name in names}
    contact = np.full(n, None, dtype=object)
    no_wrist = np.zeros(n, dtype=bool)

    joints = people.joints
    for row in np.nonzero(subject)[0]:
        image = int(gt_image[row])
        members = people.by_image[image] if image < len(people.by_image) else np.zeros(0, dtype=np.int64)
        box = boxes_px[row]
        long_side = max(box[2] - box[0], box[3] - box[1])
        wrists, owners, arms = [], [], []
        for person in members:
            for arm, (_s, _e, wrist, _h) in enumerate(ARMS):
                joint = joints[person, wrist]
                if _visible(joint):
                    wrists.append(joint)
                    owners.append(int(person))
                    arms.append(arm)
        if not wrists:
            # The frame's people were measured and none of their wrists could
            # be seen -- an observation, distinct from "no joints recorded".
            if members.size and all(np.isfinite(joints[p]).all() for p in members):
                no_wrist[row] = True
            continue
        points = np.asarray(wrists)
        scale = np.array([max(people.box[p, 2] - people.box[p, 0],
                              people.box[p, 3] - people.box[p, 1], 1e-6) for p in owners])
        edge = _point_box_distance(points, box[None, :])[0]
        centre = np.hypot(points[:, 0] - (box[0] + box[2]) / 2,
                          points[:, 1] - (box[1] + box[3]) / 2)
        normalized = edge / scale
        best = int(np.lexsort((centre / scale, normalized))[0])

        out["wrist_edge"][row] = normalized[best]
        out["wrist_centre"][row] = centre[best] / scale[best]
        out["wrist_conf"][row] = points[best, 2]
        out["hands_nearby"][row] = float(np.count_nonzero(edge <= HANDS_NEARBY * long_side))
        for name in ("wrist_edge", "wrist_centre", "wrist_conf", "hands_nearby"):
            ok[name][row] = True
        if edge[best] <= 0:
            contact[row] = HAND_CONTACT_CHOICES[0]
        elif edge[best] <= HAND_NEAR * long_side:
            contact[row] = HAND_CONTACT_CHOICES[1]
        else:
            contact[row] = HAND_CONTACT_CHOICES[2]

        # Ambiguity: the nearest wrist of anybody else against the nearest of
        # the person whose wrist is closest. 0 when nobody else has a hand up.
        holder = owners[best]
        others = [i for i, p in enumerate(owners) if p != holder]
        if others:
            second = min(normalized[i] for i in others)
            out["ambiguity"][row] = (normalized[best] + AMBIGUITY_EPS) / (second + AMBIGUITY_EPS)
        ok["ambiguity"][row] = True

        body = joints[holder]
        shoulder, elbow, wrist, hip = (body[i] for i in ARMS[arms[best]])
        _centre, torso = _torso(body)
        if torso is not None and _visible(shoulder):
            out["extension"][row] = float(np.linalg.norm(wrist[:2] - shoulder[:2])) / torso
            ok["extension"][row] = True
        if _visible(shoulder) and _visible(elbow):
            angle = _angle(shoulder, elbow, wrist)
            if angle is not None:
                out["elbow"][row] = angle
                ok["elbow"][row] = True
        if _visible(shoulder) and _visible(hip) and hip[1] - shoulder[1] > 0:
            out["wrist_height"][row] = (wrist[1] - shoulder[1]) / (hip[1] - shoulder[1])
            ok["wrist_height"][row] = True

        # Distance to the torso of the box's owner where it has one, else of
        # the nearest wrist's person.
        owner = int(gt_person[row]) if int(gt_person[row]) >= 0 else holder
        centre_point, length = _torso(joints[owner])
        if centre_point is not None:
            out["torso_distance"][row] = float(np.hypot(
                (box[0] + box[2]) / 2 - centre_point[0],
                (box[1] + box[3]) / 2 - centre_point[1])) / length
            ok["torso_distance"][row] = True
    out["ok"] = ok
    out["contact"] = contact
    out["no_wrist"] = no_wrist
    return out


# --------------------------------------------------------------------------
# assembly

EFFECTIVE = "model input"
LAYOUT = "layout"
PERSON = "on the person"
HANDS = "hands"

NO_VIEWS_WHY = (
    "This eval did not record how its model resized the frames (match table "
    "version 4 records it, for evals run from now on). Re-run the eval to see "
    "sizes in model-input pixels.")
NO_CORNERS_WHY = (
    "This match table records box sizes but not positions. Run 'Build tag "
    "analytics data' on the eval to rewrite it at version 4 -- no GPU, no "
    "re-inference.")
NO_FRAME_SIZE_WHY = "No frame in this eval has a recorded pixel size."
NO_PEOPLE_WHY = (
    "Needs the people from 'Measure box statistics' over this label set, and a "
    "match table with box positions.")
NO_JOINTS_WHY = (
    "These box measures predate joints (box measures version 4). Re-run "
    "'Measure box statistics' over this label set to record them.")

#: (key, label, group, unit, detail) for every measure, in page order. The
#: detail is the tooltip: what it is, how it is computed, and its limits.
CATALOGUE = [
    ("auto:effective size", "effective size", EFFECTIVE,
     "model-input pixels, √(width × height)",
     "The box's linear size after the eval's own resize, tile or person crop -- the "
     "pixels the model actually got. Lower is harder. Interpolation and blur are not "
     "counted: these are pixels, not information."),
    ("auto:effective short side", "effective short side", EFFECTIVE,
     "model-input pixels, the box's shorter side",
     "The thinner dimension after the model's resize. A rifle seen end-on or a pistol "
     "edge-on is thin here even when long; divide by the detector's stride (8 for a "
     "YOLO P3 head) for cells across."),
    ("auto:effective long side", "effective long side", EFFECTIVE,
     "model-input pixels, the box's longer side",
     "The longer dimension after the model's resize."),
    ("auto:view coverage", "view coverage", EFFECTIVE,
     "share of the box inside the crop or tile that held most of it, 0-1",
     "For tiling and person-crop pipelines: how much of the object the model was "
     "shown at once. Under 0.5 the box counts as not shown to the model -- a stage-one "
     "failure no second-stage model can recover."),
    ("auto:aspect ratio", "aspect ratio", LAYOUT,
     "long side ÷ short side, 1 = square",
     "How elongated the labelled box is. Separates side-on rifles from foreshortened "
     "or end-on views. A box is not a silhouette: a diagonal rifle has a squarish box."),
    ("auto:edge clearance", "edge clearance", LAYOUT,
     "distance to the nearest frame edge, in box sizes",
     "How far the box is from the frame border, relative to its own size. Near zero, "
     "the object may be cut off or lack context."),
    ("auto:touches edge", "touches edge", LAYOUT, "",
     f"Whether the box comes within {EDGE_TOUCH_PX:g} px of the frame border. A proxy "
     "for truncation, not proof: an object can end exactly at the edge."),
    ("auto:off-centre", "off-centre", LAYOUT,
     "distance from the frame centre, 0 centre to 1 corner",
     "Where in the frame the box sits. Fixed cameras put doorways and counters in "
     "fixed places, so this can expose a composition bias."),
    ("auto:object overlap", "object overlap", LAYOUT,
     "highest IoU with another labelled non-person box, 0-1",
     "How much the box overlaps other labelled objects -- crowded, ambiguous targets."),
    ("auto:overlap with labelled person", "overlap with labelled person", LAYOUT,
     "share of the box inside a labelled person box, 0-1",
     "Only where the labels themselves include people."),
    ("auto:size on person", "size on person", PERSON,
     "√(box area ÷ person area)",
     "The box's size relative to the person it belongs to: a pistol is ~0.1, a rifle "
     "held across the body ~0.3. People come from the measures pass, not the model."),
    ("auto:height on person", "height on person", PERSON,
     "box centre down the person, 0 head to 1 feet",
     "Where on the body the box is: raised (< 0.3), chest, waist (~0.5), low (> 0.7). "
     "Outside 0-1 when the box sticks out of the person's box."),
    ("auto:side offset on person", "side offset on person", PERSON,
     "box centre from the person's midline, 0 centre to 1 edge",
     "How far to the side of the body the box is -- held out versus held in front."),
    ("auto:distance to person", "distance to person", PERSON,
     "gap to the nearest person box, in that person's heights",
     "0 when the box overlaps a person; above 0 a weapon on the ground or held well "
     "away from the body."),
    ("auto:share inside person", "share inside person", PERSON,
     "share of the box inside the nearest person box, 0-1",
     "1 inside the silhouette's box, lower when the weapon extends past the body."),
    ("auto:person crowding", "person crowding", PERSON,
     "the owner's highest IoU with another person, 0-1",
     "How much the person holding this box overlaps somebody else -- occlusion "
     "between people, which crowding (a count) cannot see."),
    ("auto:wrist distance", "wrist distance", HANDS,
     "nearest visible wrist to the box border, in that person's box long sides",
     "0 when a wrist is on the box. Distance to the border, not the centre: a hand "
     "grips one end of a long rifle. Proximity is not proof of holding."),
    ("auto:wrist distance (centre)", "wrist distance (centre)", HANDS,
     "nearest visible wrist to the box centre, in the same units",
     "The same as wrist distance, measured to the box centre."),
    ("auto:wrist confidence", "wrist confidence", HANDS,
     f"the posture engine's confidence in that wrist, {KPT_SCORE_MIN:g}-1",
     f"How sure the posture engine is about the nearest wrist. Wrists under "
     f"{KPT_SCORE_MIN:g} are treated as unseen everywhere here."),
    ("auto:hand contact", "hand contact", HANDS, "",
     f"Whether the nearest visible wrist is on the box, beside it (within "
     f"{HAND_NEAR:g} of its long side), or not near it."),
    ("auto:hands nearby", "hands nearby", HANDS,
     f"visible wrists within {HANDS_NEARBY:g} of the box's long side, anyone's",
     "Several hands around one object is a multi-person interaction."),
    ("auto:arm extension", "arm extension", HANDS,
     "shoulder to wrist of the nearest wrist's arm, in torso lengths",
     "Around 0.5 an arm at the side or bent, above 1 an arm held out."),
    ("auto:elbow angle", "elbow angle", HANDS,
     "degrees at the elbow of that arm, 180 straight",
     "How bent the arm nearest the box is."),
    ("auto:wrist height", "wrist height", HANDS,
     "that wrist down the torso, 0 at the shoulder to 1 at the hip",
     "Below 0 the hand is raised above the shoulder; above 1 it hangs below the hip."),
    ("auto:hand ambiguity", "hand ambiguity", HANDS,
     "nearest wrist ÷ another person's nearest wrist, 0-1",
     "0 when only one person's hands are near; towards 1 when two people's hands are "
     "equally close and whose weapon it is cannot be read off the geometry."),
    ("auto:distance to torso", "distance to torso", HANDS,
     "box centre to the torso centre, in torso lengths",
     "How far from the body's core the box is -- the torso of the person it belongs "
     "to, or of the nearest wrist's person."),
]

#: Measures read on a logarithmic axis: sizes span orders of magnitude.
LOG_KEYS = {"auto:effective size", "auto:effective short side", "auto:effective long side"}

_CATALOGUE = {key: (label, group, unit, detail) for key, label, group, unit, detail in CATALOGUE}


def _measure(key, values, valid, **kwargs) -> Measure:
    label, group, unit, detail = _CATALOGUE[key]
    return Measure(key=key, label=label, unit=unit, detail=detail, group=group,
                   values=values, valid=valid, log=key in LOG_KEYS, **kwargs)


def _unavailable(keys, why) -> list[Unavailable]:
    return [Unavailable(key=key, label=_CATALOGUE[key][0], group=_CATALOGUE[key][1], why=why)
            for key in keys]


def _group_keys(group: str) -> list[str]:
    return [key for key, _label, g, _unit, _detail in CATALOGUE if g == group]


def measure(table, frame_w: np.ndarray, frame_h: np.ndarray, persons=None,
            person_class_ids: set | None = None) -> GeometryResult:
    """Every geometry measure this eval supports, and why the rest are missing."""
    result = GeometryResult()
    if not table.has_gt_boxes:
        why = NO_CORNERS_WHY if table.num_gt else "This eval has no ground-truth boxes."
        for group in (EFFECTIVE, LAYOUT, PERSON, HANDS):
            result.unavailable.extend(_unavailable(_group_keys(group), why))
        return result
    if frame_w.size != table.num_images or not bool(np.any(frame_w > 0)):
        for group in (EFFECTIVE, LAYOUT, PERSON, HANDS):
            result.unavailable.extend(_unavailable(_group_keys(group), NO_FRAME_SIZE_WHY))
        return result

    person_class_ids = set(person_class_ids or ())
    boxes, valid = gt_pixels(table.gt_box, table.gt_image, frame_w, frame_h)

    # -- effective size
    if table.views is None:
        result.unavailable.extend(_unavailable(_group_keys(EFFECTIVE), NO_VIEWS_WHY))
    else:
        eff = effective_size(boxes, valid, table.gt_image, table.views)
        short = np.minimum(eff["width"], eff["height"])
        long = np.maximum(eff["width"], eff["height"])
        size = np.sqrt(eff["width"] * eff["height"])
        common = dict(absent=eff["unseen"], absent_label=NO_VIEW, x_format="px")
        ok = eff["valid"] & (short > 0)
        result.measures += [
            _measure("auto:effective size", np.round(size, 1), ok, **common),
            _measure("auto:effective short side", np.round(short, 1), ok, **common),
            _measure("auto:effective long side", np.round(long, 1), ok, **common),
            _measure("auto:view coverage", np.round(eff["coverage"], 4),
                     valid & (eff["valid"] | eff["unseen"])),
        ]

    # -- layout
    lay = layout(boxes, valid, table.gt_image, table.gt_class, frame_w, frame_h,
                 person_class_ids, table.num_images)
    sized = lay["sized"]
    result.measures += [
        _measure("auto:aspect ratio", np.round(lay["aspect"], 3), sized),
        _measure("auto:edge clearance", np.round(lay["clearance"], 4), sized),
        _measure("auto:touches edge", lay["touches"], sized, kind="categorical",
                 choices=EDGE_CHOICES),
        _measure("auto:off-centre", np.round(lay["off_centre"], 4), sized),
        _measure("auto:object overlap", np.round(lay["object_iou"], 4), sized & ~lay["is_person"]),
    ]
    if person_class_ids and bool(np.any(lay["is_person"])):
        result.measures.append(_measure(
            "auto:overlap with labelled person", np.round(lay["person_overlap"], 4),
            sized & ~lay["is_person"]))
    else:
        result.unavailable += _unavailable(
            ["auto:overlap with labelled person"], "These labels have no person class.")

    # -- people
    people = people_in_pixels(persons, frame_w, frame_h, table.num_images)
    if people is None:
        result.unavailable += _unavailable(_group_keys(PERSON), NO_PEOPLE_WHY)
        result.unavailable += _unavailable(_group_keys(HANDS), NO_PEOPLE_WHY)
        return result
    measured_frames = persons.measured_mask[table.gt_image]
    rel = person_relations(boxes, sized & measured_frames, lay["is_person"], table.gt_image,
                           persons.gt_person, people)
    nobody = rel["nobody"] | (rel["subject"] & ~rel["owned"] & measured_frames)
    owned_kwargs = dict(absent=nobody, absent_label=NO_PERSON)
    near_kwargs = dict(absent=rel["nobody"], absent_label=NO_PERSON)
    result.measures += [
        _measure("auto:size on person", np.round(rel["size_ratio"], 4), rel["owned"], **owned_kwargs),
        _measure("auto:height on person", np.round(rel["height_on"], 4), rel["owned"], **owned_kwargs),
        _measure("auto:side offset on person", np.round(rel["side_on"], 4), rel["owned"],
                 **owned_kwargs),
        _measure("auto:distance to person", np.round(rel["distance"], 4), rel["near"], **near_kwargs),
        _measure("auto:share inside person", np.round(rel["inside"], 4), rel["near"], **near_kwargs),
        _measure("auto:person crowding", np.round(rel["crowding"], 4), rel["owned"], **owned_kwargs),
    ]

    if people.joints is None:
        result.unavailable += _unavailable(_group_keys(HANDS), NO_JOINTS_WHY)
        return result
    hands = hand_relations(boxes, rel["subject"], table.gt_image, persons.gt_person, people)
    ok = hands["ok"]
    wrist_kwargs = dict(absent=hands["no_wrist"] | rel["nobody"], absent_label=NO_WRIST)
    for key, name in (("auto:wrist distance", "wrist_edge"),
                      ("auto:wrist distance (centre)", "wrist_centre"),
                      ("auto:wrist confidence", "wrist_conf"),
                      ("auto:hands nearby", "hands_nearby"),
                      ("auto:arm extension", "extension"),
                      ("auto:elbow angle", "elbow"),
                      ("auto:wrist height", "wrist_height"),
                      ("auto:hand ambiguity", "ambiguity"),
                      ("auto:distance to torso", "torso_distance")):
        result.measures.append(_measure(key, np.round(hands[name], 4), ok[name], **wrist_kwargs))
    contact = hands["contact"]
    result.measures.append(_measure(
        "auto:hand contact", contact, np.array([value is not None for value in contact], dtype=bool),
        kind="categorical", choices=HAND_CONTACT_CHOICES, **wrist_kwargs))
    return result
