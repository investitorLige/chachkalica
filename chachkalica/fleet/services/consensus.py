"""Combine several label sets for one dataset into a single consensus set.

The participants are any mix of the dataset's source ``labels/`` and its
annotators' synced output under ``target/<dataset>/<username>/`` — all the same
on-disk shape (per-image ``.txt`` + optional ``annotation_tags.json``), so each
is just a named label directory here. The result is written like one more
annotator's output, to ``target/<dataset>/_consensus/``, where the preview
viewer can show it and :func:`datasets.promote_label_dir` can make it the
source labels.

Per image:

1. **Voters** are the participants that have a label file for it. A missing
   file means "didn't label this image" and abstains; an empty file is a vote
   for "nothing here".
2. **Group boxes.** When one participant drew a single box around objects
   another participant boxed individually (same class, the small boxes mostly
   inside the big one and covering most of it), the split wins: the big box is
   taken out before matching and its participant counts as having voted for
   each small box.
3. **Matching.** Boxes are grouped into clusters, at most one box per
   participant each. Participants are folded in one at a time, and each one's
   boxes are assigned to the existing clusters by optimal (Hungarian)
   assignment on ``1 - IoU`` with a small penalty for a class mismatch. Greedy
   matching would mis-pair two heavily overlapping objects; the optimal
   assignment keeps A1↔B1 and A2↔B2 together. Boxes from the same participant
   never compete — two boxes drawn by one person are two objects.
4. **Voting.** A cluster is kept when at least half the voters drew it. An
   exact tie is kept but flagged — a missed box is the commoner annotator
   mistake than an invented one.
5. **Class** is the members' majority; a tie goes to the most central member
   and is flagged. **Geometry** is the coordinate mean for boxes, and the
   medoid (highest mean IoU to the rest) when most members are polygons, since
   polygons can't be averaged. **Tags** are majority-voted per tag, ratings by
   median.

A report (``consensus_report.json`` in the output dir) records per-image
agreement, the contested images, and pairwise agreement between participants.
"""

import json
import shutil
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon, box as shapely_box
from shapely.validation import make_valid

from fleet.models import Dataset, FleetSettings
from fleet.reconcile import tag_values, txt_format, writer
from fleet.services import analytics as analytics_svc
from fleet.services import datasets as datasets_svc
from fleet.services import lsapi
from fleet.services.paths import source_root, target_root

#: Output folder under ``target/<dataset>/`` — a pseudo-annotator.
CONSENSUS_DIRNAME = "_consensus"
REPORT_FILENAME = "consensus_report.json"

#: Participant name for the dataset's own source labels/.
SOURCE_LABELS = "source labels"

DEFAULT_IOU = 0.5
#: Added to a match's cost when the classes differ: enough to pick the
#: same-class partner between two near-identical candidates, far too little to
#: stop a clear one-box class disagreement from matching.
CLASS_MISMATCH_COST = 0.1
#: A small box is "inside" a group box when this much of it lies within it...
GROUP_CHILD_INSIDE = 0.85
#: ...and the small boxes together cover at least this much of the group box.
GROUP_COVERAGE = 0.6

#: A box inside the group box covering this much of its area is the same
#: object drawn again, not one of its members.
GROUP_SAME_OBJECT = 0.8

_UNMATCHABLE = 1e6


def consensus_dir(dataset: Dataset, fs: FleetSettings | None = None) -> Path:
    return target_root(fs) / dataset.name / CONSENSUS_DIRNAME


def report_path(dataset: Dataset, fs: FleetSettings | None = None) -> Path:
    return consensus_dir(dataset, fs) / REPORT_FILENAME


def load_report(dataset: Dataset) -> dict | None:
    try:
        return json.loads(report_path(dataset).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_status(dataset: Dataset, status: str, **extra) -> None:
    """Record a not-yet-finished (or failed) run where the report page reads it."""
    path = report_path(dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer.write_atomic(path, json.dumps({"status": status, **extra}, indent=2))


def available_participants(dataset: Dataset) -> list[dict]:
    """Every label set on disk for this dataset: ``{name, dir, labels}``.

    The source labels/ first (when present), then one entry per folder under
    ``target/<dataset>/`` holding ``.txt`` files — not just active annotators,
    since a retired annotator's labels still count.
    """
    found = []
    src = datasets_svc.labels_source_dir(dataset)
    if src.is_dir():
        count = sum(1 for p in src.rglob("*.txt"))
        if count:
            found.append({"name": SOURCE_LABELS, "dir": src, "labels": count})
    base = target_root() / dataset.name
    if base.is_dir():
        for sub in sorted(base.iterdir()):
            if not sub.is_dir() or sub.name == CONSENSUS_DIRNAME:
                continue
            count = sum(1 for _ in sub.glob("*.txt"))
            if count:
                found.append({"name": sub.name, "dir": sub, "labels": count})
    return found


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def _shape(obj: dict, width: float, height: float):
    """The object as a shapely geometry in pixel space (normalized when no size)."""
    if obj.get("polygon"):
        pts = list(zip(obj["polygon"][0::2], obj["polygon"][1::2]))
        geom = Polygon([(x * width, y * height) for x, y in pts])
        if not geom.is_valid:
            geom = make_valid(geom)
        if geom.area > 0:
            return geom
    cx, cy, w, h = obj["bbox"]
    return shapely_box((cx - w / 2) * width, (cy - h / 2) * height,
                       (cx + w / 2) * width, (cy + h / 2) * height)


def _iou(a, b) -> float:
    inter = a.intersection(b).area
    if inter <= 0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def _mean_box(members: list[dict]) -> tuple[float, float, float, float]:
    """Coordinate-mean of the members' boxes, in normalized centre-xywh."""
    x1 = statistics.fmean(m["bbox"][0] - m["bbox"][2] / 2 for m in members)
    y1 = statistics.fmean(m["bbox"][1] - m["bbox"][3] / 2 for m in members)
    x2 = statistics.fmean(m["bbox"][0] + m["bbox"][2] / 2 for m in members)
    y2 = statistics.fmean(m["bbox"][1] + m["bbox"][3] / 2 for m in members)
    return ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


# --------------------------------------------------------------------------
# Clustering
# --------------------------------------------------------------------------

class _Cluster:
    """One object as seen by up to one box per participant."""

    def __init__(self, member: dict):
        self.members = [member]
        self.supporters: set[str] = set()  # participants credited via a dropped group box

    @property
    def sources(self) -> set[str]:
        return {m["source"] for m in self.members}

    @property
    def votes(self) -> set[str]:
        return self.sources | self.supporters

    def majority_class(self) -> int:
        """The members' majority class; a tie goes to the most central member."""
        counts = Counter(m["class_id"] for m in self.members).most_common()
        top = {cls for cls, n in counts if n == counts[0][1]}
        if len(top) == 1:
            return counts[0][0]
        return self.medoid([m for m in self.members if m["class_id"] in top])["class_id"]

    def medoid(self, candidates: list[dict]) -> dict:
        if len(self.members) == 1:
            return candidates[0]
        return max(candidates, key=lambda c: sum(
            _iou(c["geom"], m["geom"]) for m in self.members if m is not c))

    def mean_iou(self, geom) -> float:
        return statistics.fmean(_iou(geom, m["geom"]) for m in self.members)


def _split_group_boxes(per_source: dict[str, list[dict]]) -> tuple[dict, list[tuple[str, set]]]:
    """Take out boxes one participant drew around objects another boxed singly.

    Runs on the raw boxes, before matching: a box around two people has IoU
    of about 0.5 with each of them, so matching first could fold one of the
    small boxes into the big one's cluster and hide the split.

    A box X of participant S is a group box when some other participant T drew
    ≥2 boxes of X's class that each lie mostly inside X and together cover
    most of it — unless S itself also drew boxes like that inside X (drawing a
    group *and* its members is deliberate, not a disagreement).

    Returns the boxes without the group boxes, and ``(S, ids of the small
    boxes)`` credits: S covered those objects, so it counts as a vote for them.
    """
    def inside(small, big_geom):
        return (small["class_id"] == big["class_id"] and small["geom"].area > 0
                and small["geom"].intersection(big_geom).area / small["geom"].area
                >= GROUP_CHILD_INSIDE)

    dropped, credits = set(), []
    for name, boxes in per_source.items():
        for big in boxes:
            geom = big["geom"]
            if geom.area <= 0 or any(inside(b, geom) for b in boxes if b is not big):
                continue
            children = set()
            for other, other_boxes in per_source.items():
                if other == name:
                    continue
                inner = [b for b in other_boxes if inside(b, geom)]
                if any(b["geom"].area >= GROUP_SAME_OBJECT * geom.area for b in inner):
                    continue  # they drew the big object too, so they agree with it
                if len(inner) < 2:
                    continue
                union = inner[0]["geom"]
                for b in inner[1:]:
                    union = union.union(b["geom"])
                if union.intersection(geom).area / geom.area >= GROUP_COVERAGE:
                    children |= {b["id"] for b in inner}
            if children:
                dropped.add(big["id"])
                credits.append((name, children))
    kept = {name: [b for b in boxes if b["id"] not in dropped]
            for name, boxes in per_source.items()}
    return kept, credits


def _cluster_boxes(per_source: dict[str, list[dict]], iou_threshold: float) -> list[_Cluster]:
    """Fold each participant's boxes into clusters by optimal assignment."""
    clusters: list[_Cluster] = []
    # Most boxes first: the richest annotation seeds the clusters, so later
    # participants match against as complete a picture as possible.
    order = sorted(per_source, key=lambda name: (-len(per_source[name]), name))
    for name in order:
        boxes = per_source[name]
        if not boxes:
            continue
        if not clusters:
            clusters.extend(_Cluster(b) for b in boxes)
            continue
        classes = [c.majority_class() for c in clusters]
        cost = []
        for b in boxes:
            row = []
            for cluster, cls in zip(clusters, classes):
                iou = cluster.mean_iou(b["geom"])
                if iou < iou_threshold:
                    row.append(_UNMATCHABLE)
                else:
                    row.append(1 - iou + (CLASS_MISMATCH_COST if b["class_id"] != cls else 0))
            cost.append(row)
        rows, cols = linear_sum_assignment(cost)
        matched = set()
        for r, c in zip(rows, cols):
            if cost[r][c] < _UNMATCHABLE:
                clusters[c].members.append(boxes[r])
                matched.add(r)
        clusters.extend(_Cluster(b) for i, b in enumerate(boxes) if i not in matched)
    return clusters


# --------------------------------------------------------------------------
# Tags
# --------------------------------------------------------------------------

def _vote_value(values: list):
    """Majority of tag answers; ratings by median. (value, tied)."""
    if not values:
        return None, False
    if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        return int(round(statistics.median(values))), False
    keyed = Counter(json.dumps(v, sort_keys=True) for v in values).most_common()
    tied = len(keyed) > 1 and keyed[0][1] == keyed[1][1]
    return json.loads(keyed[0][0]), tied


def _vote_tags(answer_sets: list[dict]) -> tuple[dict, bool]:
    """Vote every tag across several ``{name: value}`` dicts."""
    out, any_tie = {}, False
    for name in sorted({n for answers in answer_sets for n in answers}):
        value, tied = _vote_value([a[name] for a in answer_sets if name in a])
        any_tie |= tied
        if value is not None:
            out[name] = value
    return out, any_tie


def _image_tags(document: dict | None, image_name: str, objects: list[dict]) -> tuple[dict, list[dict]]:
    """(frame answers, per-object box answers) from one participant's sidecar.

    Boxes join on ``row``, and only when the stored class still agrees with
    the ``.txt`` — a stale sidecar contributes nothing rather than the wrong
    box's answers.
    """
    box_tags = [{} for _ in objects]
    if not document:
        return {}, box_tags
    entry = (document.get("images") or {}).get(image_name) or {}
    for box in entry.get("boxes") or []:
        row = box.get("row")
        if isinstance(row, int) and 0 <= row < len(objects) \
                and box.get("class_id") == objects[row]["class_id"]:
            box_tags[row] = box.get("tags") or {}
    return entry.get("frame") or {}, box_tags


# --------------------------------------------------------------------------
# One image
# --------------------------------------------------------------------------

def consensus_for_image(labels: dict[str, tuple[int, int, list[dict]]],
                        tags: dict[str, tuple[dict, list[dict]]],
                        size: tuple[int, int],
                        iou_threshold: float = DEFAULT_IOU) -> dict:
    """Combine one image's labels from each voter.

    ``labels`` maps participant -> parsed ``(w, h, objects)`` (only voters, i.e.
    participants with a label file); ``tags`` maps participant ->
    ``(frame answers, per-object box answers)``. ``size`` is the image's pixel
    size, used so IoU is measured in pixels rather than stretched by the
    aspect ratio.

    Returns ``{objects, box_tags, frame, stats, clusters}`` where ``clusters``
    describes every cluster (kept or not) by its participants, for the
    pairwise-agreement tally.
    """
    width, height = size if all(size) else (1, 1)
    per_source = {}
    for name, (_w, _h, objects) in labels.items():
        box_tags = tags.get(name, ({}, []))[1]
        per_source[name] = [
            {**obj, "source": name, "id": (name, i), "geom": _shape(obj, width, height),
             "tags": box_tags[i] if i < len(box_tags) else {}}
            for i, obj in enumerate(objects)
        ]

    per_source, credits = _split_group_boxes(per_source)
    clusters = _cluster_boxes(per_source, iou_threshold)
    for name, child_ids in credits:
        for cluster in clusters:
            if any(m["id"] in child_ids for m in cluster.members):
                cluster.supporters.add(name)

    voters = len(labels)
    objects, box_tags = [], []
    stats = {"voters": voters, "clusters": len(clusters), "kept": 0, "dropped": 0,
             "ties": 0, "class_conflicts": 0, "tag_conflicts": 0,
             "group_boxes": len(credits), "unanimous": 0}
    described = []
    for cluster in clusters:
        classes = {m["class_id"] for m in cluster.members}
        described.append({"classes": {m["source"]: m["class_id"] for m in cluster.members}})
        votes = len(cluster.votes)
        if votes * 2 < voters:
            stats["dropped"] += 1
            continue
        if votes * 2 == voters and voters > 1:
            stats["ties"] += 1
        if len(classes) > 1:
            stats["class_conflicts"] += 1
        if votes == voters and len(cluster.members) == voters and len(classes) == 1:
            stats["unanimous"] += 1
        stats["kept"] += 1

        cls = cluster.majority_class()
        same_class = [m for m in cluster.members if m["class_id"] == cls]
        polygons = [m for m in same_class if m.get("polygon")]
        if polygons and len(polygons) * 2 >= len(same_class):
            best = cluster.medoid(polygons)
            obj = {"class_id": cls, "bbox": best["bbox"], "polygon": best["polygon"]}
        else:
            obj = {"class_id": cls, "bbox": _mean_box(same_class), "polygon": None}
        objects.append(obj)
        voted, tag_tied = _vote_tags([m["tags"] for m in same_class if m["tags"]])
        stats["tag_conflicts"] += int(tag_tied)
        box_tags.append(voted)

    frame, frame_tied = _vote_tags([tags[name][0] for name in labels if name in tags and tags[name][0]])
    stats["tag_conflicts"] += int(frame_tied)
    return {"objects": objects, "box_tags": box_tags, "frame": frame,
            "stats": stats, "clusters": described}


def _agreement(stats: dict) -> float:
    """Share of clusters every voter agreed on (box and class); 1.0 when empty."""
    if not stats["clusters"]:
        return 1.0
    return stats["unanimous"] / stats["clusters"]


def _contested(stats: dict) -> bool:
    return bool(stats["dropped"] or stats["ties"] or stats["class_conflicts"]
                or stats["tag_conflicts"] or stats["group_boxes"])


# --------------------------------------------------------------------------
# Whole dataset
# --------------------------------------------------------------------------

def build_consensus(dataset: Dataset, participants: list[dict],
                    iou_threshold: float = DEFAULT_IOU) -> dict:
    """Write the consensus of ``participants`` (``{name, dir}``) for every image.

    Replaces anything previously in the consensus folder. Images no
    participant labeled get no file (they stay unlabeled); images every voter
    left empty get an empty one.
    """
    if len(participants) < 2:
        raise ValueError("Consensus needs at least two label sets.")
    out_dir = consensus_dir(dataset)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    images = lsapi.list_dataset_images(source_root() / dataset.name)
    documents = {p["name"]: _load_tags(p["dir"]) for p in participants}
    names = [p["name"] for p in participants]
    pair_stats = {(a, b): {"both": 0, "agree": 0, "a_only": 0, "b_only": 0}
                  for i, a in enumerate(names) for b in names[i + 1:]}

    per_image, tag_images = [], {}
    totals = Counter()
    for index, image in enumerate(images):
        labels, tags = {}, {}
        for p in participants:
            label_file = datasets_svc.find_label_file(Path(p["dir"]), image.name)
            if label_file is None:
                continue
            parsed = txt_format.parse_label_text(label_file.read_text(encoding="utf-8"))
            labels[p["name"]] = parsed
            tags[p["name"]] = _image_tags(documents[p["name"]], image.name, parsed[2])
        if not labels:
            totals["unlabeled"] += 1
            continue

        size = next(((w, h) for w, h, _ in labels.values() if w and h), None)
        if size is None:
            size = analytics_svc._image_dimensions(image) or (0, 0)
        result = consensus_for_image(labels, tags, size, iou_threshold)

        writer.write_atomic(out_dir / writer.label_filename(image.name),
                            txt_format.objects_to_text(size[0], size[1], result["objects"]))
        entry = _tag_entry(result)
        if entry:
            tag_images[image.name] = entry

        _tally_pairs(pair_stats, set(labels), result["clusters"])
        stats = result["stats"]
        totals["images"] += 1
        totals["contested"] += int(_contested(stats))
        for key in ("kept", "dropped", "ties", "class_conflicts", "tag_conflicts", "group_boxes"):
            totals[key] += stats[key]
        per_image.append({"index": index, "image": image.name,
                          "agreement": round(_agreement(stats), 3),
                          "contested": _contested(stats), **stats})

    specs = datasets_svc.dataset_tag_specs(dataset)
    if tag_images:
        writer.write_atomic(
            tag_values.tags_path(out_dir),
            json.dumps(tag_values.build_document(
                dataset=dataset.name, annotator=CONSENSUS_DIRNAME, specs=specs,
                images=tag_images), indent=1))

    report = {
        "status": "done",
        "dataset": dataset.name,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "participants": names,
        "iou_threshold": iou_threshold,
        "totals": dict(totals),
        "pairs": [{"a": a, "b": b, **s, "f1": _pair_f1(s)} for (a, b), s in pair_stats.items()],
        # Worst first: what the operator should look at.
        "images": sorted(per_image, key=lambda r: (not r["contested"], r["agreement"], r["index"])),
    }
    writer.write_atomic(out_dir / REPORT_FILENAME, json.dumps(report, indent=1))
    return report


def _load_tags(labels_dir) -> dict | None:
    """A label dir's ``annotation_tags.json``, or None when absent/unreadable."""
    try:
        return json.loads(tag_values.tags_path(labels_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _tag_entry(result: dict) -> dict | None:
    """The sidecar entry for the consensus objects, rows matching the ``.txt``."""
    entry = {}
    if result["frame"]:
        entry["frame"] = result["frame"]
    if any(result["box_tags"]):
        entry["boxes"] = [{"row": row, "class_id": obj["class_id"], "tags": answers}
                          for row, (obj, answers)
                          in enumerate(zip(result["objects"], result["box_tags"]))]
    return entry or None


def _tally_pairs(pair_stats: dict, voters: set[str], clusters: list[dict]) -> None:
    """Count, per pair of participants who both labeled the image, boxes they
    agree on (same cluster, same class) and boxes only one of them drew."""
    for (a, b), s in pair_stats.items():
        if a not in voters or b not in voters:
            continue
        s["both"] += 1
        for c in clusters:
            has_a, has_b = a in c["classes"], b in c["classes"]
            if has_a and has_b and c["classes"][a] == c["classes"][b]:
                s["agree"] += 1
            elif has_a and has_b:
                s["a_only"] += 1
                s["b_only"] += 1
            elif has_a:
                s["a_only"] += 1
            elif has_b:
                s["b_only"] += 1


def _pair_f1(s: dict) -> float | None:
    drawn = 2 * s["agree"] + s["a_only"] + s["b_only"]
    return round(2 * s["agree"] / drawn, 3) if drawn else None
