"""Score an eval over slices of its dataset defined by annotation tags.

An eval answers one question — how good is this model on this dataset. The
dataset's annotation tags (``fleet.AnnotationTag``, answered by annotators and
synced out as ``annotation_tags.json`` next to the labels) split that dataset
into slices the headline number hides: rainy frames, night frames, occluded
boxes, small-and-far boxes, rainy *and* night. This module answers the same
question for any of them, with no second inference pass.

It works off two artifacts, joined on nothing more than filenames and row
numbers:

* the eval's ``*_matches.json`` — every prediction's and ground-truth box's
  match outcome, dumped once by the trainer (``metrics.match_table``);
* the dataset's ``annotation_tags.json`` — every image's and box's tag answers.

Why a table rather than re-running the eval per slice: matching is per-image
and threshold-independent up to the stored IoU, so dropping images from the set
cannot change any surviving prediction's verdict. Re-sorting the table's rows
by score and walking them reproduces the trainer's own AP accumulation, for the
whole set or any part of it — which is what makes an arbitrary intersection of
tags cost milliseconds instead of a GPU pass.

**Three populations, three metric sets.** A frame tag selects images, so a
slice of frames is a whole little dataset and gets everything. A box tag
selects *ground-truth boxes*, and a prediction carries no tags — an unmatched
false positive belongs to no box, so it cannot be attributed to "occluded".
Box-tag slices therefore report recall, misses, mean IoU and the score
distribution, and no precision or mAP. Reporting one would mean inventing an
attribution nobody measured.

A **person** tag is the way out of that, for the questions that are really
about people. Where a box tag can only describe someone who was carrying
something worth labelling, the people the measures pass found are a population
in their own right, and each one is a yes/no per class asked twice — is there a
weapon on them in the labels, and did the model say there was. A false positive
now has an owner (the person it landed on), and a person carrying nothing is a
row rather than an absence, so precision, specificity and accuracy exist here
and only here. Two things make that honest rather than convenient: it needs a
prediction's box, which is why the match table grew a geometry block at
version 3, and it is not an accounting of boxes — a weapon on the ground
belongs to no person, so :func:`person_orphans` counts those separately instead
of letting them disappear between the two views.

The aggregation here is a second implementation of the trainer's accumulation,
which is a thing worth being nervous about. It checks itself: the unfiltered
slice must reproduce the eval's stored ``map50``/``precision``/``recall``, and
:func:`report` surfaces the comparison rather than hiding it.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import MutableMapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from fleet.reconcile import tag_values
from training.services import box_geometry, local_quality

#: What the trainer names the artifact (``metrics.match_table`` written by
#: ``ml/train.py::_write_match_table``): ``eval_matches.json`` for a base eval,
#: ``predictions_matches.json`` for a chachak pipeline eval.
MATCH_TABLE_SUFFIX = "_matches.json"

#: Match table versions this build can read. Version 2 added ``gt.w``/``gt.h``
#: (each box's extent as a fraction of its frame); version 1 carries no
#: geometry and simply leaves the size tag unavailable, which is a sentence on
#: the page rather than a refusal to render it. Version 3 added ``pred.geom``,
#: the operating set's boxes, without which a prediction cannot be attributed
#: to a person and the per-person section says so instead of rendering.
#: Version 4 added ground-truth corners, each prediction's best overlap with
#: another class's box, and the views the model was run on (see
#: ``friendy_chachkalica/input_geometry.py``) -- what the box geometry and error
#: taxonomy below are measured from.
SUPPORTED_MATCH_TABLE_VERSIONS = (1, 2, 3, 4)

#: The bucket an image or box with no answer for a tag falls into. Named, not
#: dropped: "the model is worse on the frames nobody tagged" is a finding about
#: the annotation job, and silently excluding them would hide it.
UNANSWERED = "(unanswered)"

#: The bucket a measured tag's image or box falls into when nothing measured
#: it. Distinct from UNANSWERED: nobody was ever asked, so "the annotators
#: skipped these" would be the wrong story.
UNMEASURED = "(not measured)"

#: The computed tags, named in one place. The ``auto:`` prefix cannot collide
#: with an annotator's tag: ``fleet.AnnotationTag.NAME_PATTERN`` forbids ":", so
#: this is collision-proof by construction rather than by convention -- which
#: matters, because the masks are keyed by name and a collision would silently
#: merge a measured slice into an answered one.
CROWDING_TAG = "auto:crowding"
BOX_SIZE_TAG = "auto:box size"
BOX_WIDTH_TAG = "auto:box width"
BOX_HEIGHT_TAG = "auto:box height"
#: The three ways of saying how big a ground-truth box is, all from one geometry.
BOX_SHAPE_TAGS = (BOX_SIZE_TAG, BOX_WIDTH_TAG, BOX_HEIGHT_TAG)
BRIGHTNESS_TAG = "auto:brightness"
CONTRAST_TAG = "auto:contrast"
POSE_TAG = "auto:pose"
PERSON_SIZE_TAG = "auto:person size"
TORSO_ANGLE_TAG = "auto:torso angle"
HIP_FLEXION_TAG = "auto:hip flexion"
KEYPOINT_VISIBILITY_TAG = "auto:keypoint visibility"
#: The ground-truth box's class in the *dataset's* own taxonomy, which is not
#: the class the eval scored it as whenever a ``class_map`` collapsed several
#: dataset classes onto one model class. Without this tag such an eval reports
#: one undivided class and every other slice silently inherits the mix: a
#: measure whose buckets happen to sort the collapsed classes reads as a
#: finding about the measure. See :func:`build_class_alias`.
SOURCE_CLASS_TAG = "auto:source class"

#: Which dataset each frame of a merged dataset originally came from, and the
#: merges it passed through on the way (see ``fleet.services.image_sources``).
SOURCE_DATASET_TAG = "auto:source dataset"
MERGE_PATH_TAG = "auto:merge path"
#: The console folder (``admin_folders``) the frame's dataset is filed in --
#: the origin dataset's for a merged frame, the eval's own dataset otherwise.
DATASET_FOLDER_TAG = "auto:dataset folder"
#: The bucket for a frame whose dataset sits at the root, in no folder, or is
#: no longer a dataset row the console knows.
NO_FOLDER = "(no folder)"

NO_IMAGE_SOURCES_DETAIL = (
    "This dataset's images carry no source-dataset references. A merge records "
    "them; for a dataset merged before that, select it and run 'Fill image "
    "sources from merge filenames'."
)

#: The bucket a box gets when the pass ran and found nobody around it. Kept
#: distinct from UNMEASURED, which means the pass never looked: "the posture
#: model could not see a person here" is an observation, and usually the
#: interesting one.
NO_PERSON = "(no person)"

#: Measured tags that come from the dataset's image-measures sidecar, mapped to
#: the key they are stored under there.
IMAGE_MEASURE_TAGS = [
    (BRIGHTNESS_TAG, "brightness", "brightness", "mean luma of the frame, 0-255"),
    (CONTRAST_TAG, "contrast", "contrast",
     "the frame's 5th-95th percentile luma spread, 0-255"),
    ("auto:dark share", "dark share", "dark share",
     "share of the frame's pixels at luma 16 or below, 0-1"),
    ("auto:clipped share", "clipped share", "clipped share",
     "share of the frame's pixels at luma 239 or above, 0-1"),
    ("auto:entropy", "entropy", "entropy", "Shannon entropy of the luma histogram, 0-8 bits"),
    ("auto:edge density", "edge density", "edge density",
     "share of Canny edge pixels at a 1024 px long side, 0-1"),
    ("auto:noise", "noise", "noise",
     "Immerkær noise estimate, luma units (σ), native resolution"),
    ("auto:blockiness", "blockiness", "blockiness",
     "step across 8 px block edges over the step inside blocks, ~1 = none"),
    ("auto:colourfulness", "colourfulness", "colourfulness",
     "Hasler-Süsstrunk colourfulness, 0 = grey"),
]

#: What each frame-quality measure is and where it misleads, for the tooltip.
IMAGE_MEASURE_DESCRIPTIONS = {
    BRIGHTNESS_TAG: "Mean luma. Says how exposed the frame is, not whether any object in it is visible.",
    CONTRAST_TAG: "Usable tonal range: low means fog, glare, night IR or bad exposure.",
    "auto:dark share": "Detail crushed to black -- what mean brightness hides when a "
                       "frame is half lit.",
    "auto:clipped share": "Detail blown to white: glare, headlights, a window behind the scene.",
    "auto:entropy": "How much tonal information the frame holds. Low on flat, washed-out "
                    "or near-black frames.",
    "auto:edge density": "Clutter: how much structure there is for a detector to confuse "
                         "with an object. Scale-dependent, hence measured at a fixed size.",
    "auto:noise": "Sensor noise, high in low light and on gain-boosted night footage. A "
                  "textured scene reads somewhat noisy too.",
    "auto:blockiness": "8x8 codec block artifacts, which break up thin structures like a "
                       "pistol slide. Blind to most H.264/H.265 damage, which is not 8x8.",
    "auto:colourfulness": "How much colour the pixels carry. Near 0 for IR and monochrome "
                          "cameras -- and for grey scenes shot in colour; only camera "
                          "metadata can tell those apart.",
}

#: The frame-wide colour mode: a categorical cut of colourfulness, because
#: "IR / monochrome vs colour" is a split people ask for by name.
COLOUR_MODE_TAG = "auto:colour mode"
#: Pinned to ``fleet.services.image_quality.MONOCHROME_COLOURFULNESS``.
MONOCHROME_COLOURFULNESS = 3.0

NO_FRAME_QUALITY_DETAIL = (
    "These image measurements predate the frame-quality measures. Re-run "
    "'Measure image statistics' on the dataset -- no GPU, no re-inference."
)

#: The joint geometry the posture engine decides each pose from, published by
#: the box-measures pass beside the pose itself: (tag, sidecar key, label,
#: unit). The keys are pinned against ``build_measures.POSE_GEOMETRY``. Where a
#: pose is three named buckets these are the numbers under them, so they draw
#: as curves -- recall against how far a person leans, not against a word.
POSE_GEOMETRY_TAGS = [
    (TORSO_ANGLE_TAG, "torso angle", "torso angle",
     "degrees off vertical, 0 upright to 90 flat"),
    (HIP_FLEXION_TAG, "hip flexion", "hip flexion",
     "degrees at the hip, ~90 bent (seated) to 180 straight"),
    (KEYPOINT_VISIBILITY_TAG, "keypoint visibility", "keypoint visibility",
     "share of the 17 body joints the pose model could see, 0-1"),
]

NO_POSE_GEOMETRY_DETAIL = (
    "These box measures predate posture angles. Re-run 'Measure box "
    "statistics' over this label set to record them."
)

#: What the computed tags are, for the surfaces that have to describe them
#: before any eval exists -- the evaluate forms. Kept beside the builders below
#: so the description and the thing described cannot drift apart. ``shape``
#: says whether the tag is a number (drawn as a curve by ``tag_curves``) or a
#: set of named outcomes; ``pass`` which artifact produces it.
AUTO_TAG_CATALOGUE = [
    {
        "name": CROWDING_TAG, "label": "crowding", "scope": tag_values.FRAME,
        "shape": "numeric", "pass": "match table",
        "detail": "How many ground-truth boxes share the frame.",
        "needs": "",
    },
    {
        "name": BOX_SIZE_TAG, "label": "box size", "scope": tag_values.REGION,
        "shape": "numeric", "pass": "match table",
        "detail": "Each ground-truth box's linear size as a fraction of its frame.",
        "needs": "a match table that records box geometry -- written by every "
                 "eval from now on; an older eval needs 'Build tag analytics data'.",
    },
    {
        "name": BOX_WIDTH_TAG, "label": "box width", "scope": tag_values.REGION,
        "shape": "numeric", "pass": "match table",
        "detail": "Each ground-truth box's width in pixels.",
        "needs": "the same as box size.",
    },
    {
        "name": BOX_HEIGHT_TAG, "label": "box height", "scope": tag_values.REGION,
        "shape": "numeric", "pass": "match table",
        "detail": "Each ground-truth box's height in pixels.",
        "needs": "the same as box size.",
    },
    {
        "name": BRIGHTNESS_TAG, "label": "brightness", "scope": tag_values.FRAME,
        "shape": "numeric", "pass": "image measures",
        "detail": "How bright the frame is, as mean luma.",
        "needs": "one 'Measure image statistics' pass over the dataset.",
    },
    {
        "name": PERSON_SIZE_TAG, "label": "person size", "scope": tag_values.REGION,
        "shape": "numeric", "pass": "box measures",
        "detail": "How big the person this box belongs to is, in pixels "
                  "(√ of the person box's area).",
        "needs": "one 'Measure box statistics' pass over this label set.",
    },
    {
        "name": SOURCE_CLASS_TAG, "label": "source class", "scope": tag_values.REGION,
        "shape": "categorical", "pass": "box measures",
        "detail": "Which class each box carries in the dataset's own taxonomy, "
                  "before any class map collapsed it.",
        "needs": "one 'Measure box statistics' pass over this label set.",
    },
    {
        "name": POSE_TAG, "label": "pose", "scope": tag_values.REGION,
        "shape": "categorical", "pass": "box measures",
        "detail": "What the person this box belongs to is doing -- standing, "
                  "sitting or lying.",
        "needs": "one 'Measure box statistics' pass over this label set.",
    },
    {
        "name": TORSO_ANGLE_TAG, "label": "torso angle", "scope": tag_values.REGION,
        "shape": "numeric", "pass": "box measures",
        "detail": "How far the person this box belongs to leans from upright, "
                  "in degrees -- 0 standing straight, 90 flat on the ground.",
        "needs": "one 'Measure box statistics' pass over this label set.",
    },
    {
        "name": HIP_FLEXION_TAG, "label": "hip flexion", "scope": tag_values.REGION,
        "shape": "numeric", "pass": "box measures",
        "detail": "How bent the person this box belongs to is at the hip, in "
                  "degrees -- about 90 seated, about 180 standing or lying straight.",
        "needs": "one 'Measure box statistics' pass over this label set.",
    },
    {
        "name": KEYPOINT_VISIBILITY_TAG, "label": "keypoint visibility",
        "scope": tag_values.REGION, "shape": "numeric", "pass": "box measures",
        "detail": "How much of the person this box belongs to the pose model "
                  "could see -- the share of their 17 body joints it found. Low "
                  "means occluded or cut off by the frame.",
        "needs": "one 'Measure box statistics' pass over this label set.",
    },
    {
        "name": SOURCE_DATASET_TAG, "label": "source dataset", "scope": tag_values.FRAME,
        "shape": "categorical", "pass": "image sources",
        "detail": "Which dataset the frame originally came from, for a merged dataset.",
        "needs": "a dataset built by merge, or 'Fill image sources from merge "
                 "filenames' on an older merge.",
    },
    {
        "name": MERGE_PATH_TAG, "label": "merge path", "scope": tag_values.FRAME,
        "shape": "categorical", "pass": "image sources",
        "detail": "Every dataset the frame passed through, for a dataset merged "
                  "from other merges -- e.g. A → AB.",
        "needs": "a dataset merged from another merged dataset.",
    },
    {
        "name": DATASET_FOLDER_TAG, "label": "dataset folder", "scope": tag_values.FRAME,
        "shape": "categorical", "pass": "image sources",
        "detail": "Which console folder the frame's dataset is filed in -- the "
                  "source dataset's folder for a merged frame.",
        "needs": "datasets filed into folders on the Datasets list; for a merge, "
                 "its image sources.",
    },
    {
        "name": CONTRAST_TAG, "label": "contrast", "scope": tag_values.FRAME,
        "shape": "numeric", "pass": "image measures",
        "detail": "How much tonal range the frame has -- low means washed out, "
                  "fogged or badly exposed.",
        "needs": "one 'Measure image statistics' pass over the dataset.",
    },
]

#: What each family of generated measures needs, for the catalogue's "needs".
_GEOMETRY_NEEDS = {
    box_geometry.EFFECTIVE: ("match table",
                             "an eval run from now on, which records how its model resized "
                             "the frames (match table version 4)."),
    box_geometry.LAYOUT: ("match table",
                          "a version 4 match table -- 'Build tag analytics data' rewrites an "
                          "older eval's, no GPU."),
    box_geometry.PERSON: ("box measures",
                          "'Measure box statistics' over this label set, and a version 4 "
                          "match table."),
    box_geometry.HANDS: ("box measures",
                         "'Measure box statistics' at version 4 (it keeps the joints), and a "
                         "version 4 match table."),
}
AUTO_TAG_CATALOGUE += [
    {"name": key, "label": label, "scope": tag_values.REGION,
     "shape": "categorical" if key in ("auto:touches edge", "auto:hand contact") else "numeric",
     "pass": _GEOMETRY_NEEDS[group][0], "detail": detail, "needs": _GEOMETRY_NEEDS[group][1],
     "group": group}
    for key, label, group, _unit, detail in box_geometry.CATALOGUE
]
AUTO_TAG_CATALOGUE += [
    {"name": local_quality.tag_name(key), "label": label, "scope": tag_values.REGION,
     "shape": "numeric", "pass": "local quality", "detail": detail,
     "needs": "one 'Measure local quality' pass over this label set (CPU) and a version 4 "
              "match table.", "group": "box visibility"}
    for key, label, _unit, detail in local_quality.MEASURES
]
AUTO_TAG_CATALOGUE += [
    {"name": name, "label": label, "scope": tag_values.FRAME, "shape": "numeric",
     "pass": "image measures", "detail": IMAGE_MEASURE_DESCRIPTIONS[name],
     "needs": "one 'Measure image statistics' pass over the dataset.", "group": "frame quality"}
    for name, _key, label, _unit in IMAGE_MEASURE_TAGS
    if name not in (BRIGHTNESS_TAG, CONTRAST_TAG)
] + [{
    "name": COLOUR_MODE_TAG, "label": "colour mode", "scope": tag_values.FRAME,
    "shape": "categorical", "pass": "image measures",
    "detail": "Colour or monochrome (IR night mode, a monochrome camera, a colourless scene).",
    "needs": "one 'Measure image statistics' pass over the dataset.", "group": "frame quality",
}]

#: Buckets a continuous measure is cut into. Three, because low/medium/high is
#: the coarsest split that can show a trend rather than only a contrast.
TERCILE_LABELS = ("low", "medium", "high")

#: Free-text tags can have as many distinct answers as there are images, which
#: is not a grouping. Only the most common ones become groups.
MAX_TEXT_VALUES = 25

#: Slices smaller than this are still computed, but flagged: an AP over a
#: handful of boxes is noise with a decimal point on it.
SMALL_SLICE_BOXES = 30

#: A slice of people rather than of frames or of ground-truth boxes. Not one of
#: ``tag_values``' scopes: those mirror what an annotator can be asked for, and
#: nobody annotates a person the posture pass invented.
PERSON_SCOPE = "person"


def match_table_artifact(output_dir: str | Path | None) -> Path | None:
    """The one ``*_matches.json`` in an eval's output directory, or None.

    Located by suffix rather than by name for the same reason the hard-images
    viewer does it: a base eval writes ``eval_matches.json`` and a chachak
    pipeline eval ``predictions_matches.json``, and the caller should not have
    to know which kind of eval it is holding.
    """
    if not output_dir:
        return None
    directory = Path(output_dir)
    if not directory.is_dir():
        return None
    for path in sorted(directory.glob(f"*{MATCH_TABLE_SUFFIX}")):
        return path
    return None


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


@dataclass
class MatchTable:
    """One eval's match outcomes, as numpy columns.

    Prediction rows arrive here already sorted by descending score (ties in the
    trainer's own concatenation order), because that is the order every metric
    is accumulated in and re-sorting per slice would be the same sort a hundred
    times. Ground-truth rows keep their natural order: they are joined by index
    from ``pred.gt``, and by (image, row) from the tag sidecar.
    """

    path: Path
    version: int
    iou_thresholds: list[float]
    score_threshold: float
    score_floor: float
    backfilled: bool
    classes: dict[int, str]
    images: list[str]

    gt_image: np.ndarray
    gt_class: np.ndarray
    gt_row: np.ndarray
    #: Box extent as a fraction of its frame, ``-1`` where the table does not
    #: know it (a version 1 table, or a record that never stored a frame size).
    gt_w: np.ndarray
    gt_h: np.ndarray

    # AP set: raw, NMS-free, down to the score floor.
    pred_image: np.ndarray
    pred_class: np.ndarray
    pred_score: np.ndarray
    pred_iou: np.ndarray
    pred_gt: np.ndarray

    # Operating set: the same rows unless the eval used an operating NMS
    # threshold, in which case precision/recall/F1 come from the suppressed set.
    op_class: np.ndarray
    op_image: np.ndarray
    op_score: np.ndarray
    op_iou: np.ndarray
    op_gt: np.ndarray
    operating_is_ap: bool

    #: Operating-set predictions that carry a box, as positions into the ``op_*``
    #: columns above, with their normalized xyxy alongside. Sparse on purpose --
    #: version 3 writes geometry only at and above the operating confidence, so
    #: these are the rows a per-person question can be asked of, and
    #: ``geom_cut`` is the lowest confidence any of them was written at.
    op_geom_row: np.ndarray
    op_geom_box: np.ndarray
    geom_cut: float

    #: ``{iou_threshold: (claim_score, claim_iou)}`` per ground-truth box,
    #: filled on first use — only box-tag slices need it.
    claims: dict = field(default_factory=dict)
    #: Derived arrays ``tag_curves`` reuses across requests (per-class row
    #: indices, the operating set's micro verdicts), keyed by what they depend on.
    cache: dict = field(default_factory=dict)
    #: Each image's own size in pixels, ``-1`` where the record never stored
    #: one. Empty for a table written before frame sizes were recorded; see
    #: :func:`frame_pixels` for where those get theirs instead.
    frame_w: np.ndarray = field(default_factory=lambda: np.zeros(0))
    frame_h: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: Version 4: each ground-truth box's normalized xyxy, one row per box,
    #: ``-1`` where the record had no frame size. Empty on an older table.
    gt_box: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    #: Version 4: per prediction (AP set and operating set, in their sorted
    #: order) the best IoU with a ground-truth box of *another* class and which
    #: box that was, ``-1`` for none. Empty on an older table.
    pred_iou_other: np.ndarray = field(default_factory=lambda: np.zeros(0))
    pred_gt_other: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    op_iou_other: np.ndarray = field(default_factory=lambda: np.zeros(0))
    op_gt_other: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    #: Version 4: per image, an ``[k, 6]`` array of ``x0, y0, x1, y1, sx, sy``
    #: views in frame pixels (``None`` for an image the eval could not
    #: describe), or ``None`` for the whole table.
    views: list | None = None
    #: The match IoU the reader asked to score at (see :func:`at_iou`), or
    #: ``None`` for the eval's own -- see :attr:`primary_iou`.
    match_iou: float | None = None

    @property
    def default_iou(self) -> float:
        """The IoU the eval itself reports its single-threshold numbers at."""
        return 0.5 if 0.5 in self.iou_thresholds else self.iou_thresholds[0]

    @property
    def primary_iou(self) -> float:
        """The IoU every single-threshold number on the page is scored at:
        what a box must overlap its labelled box by to count as finding it."""
        return self.default_iou if self.match_iou is None else self.match_iou

    @property
    def at_default_iou(self) -> bool:
        return abs(self.primary_iou - self.default_iou) < 1e-9

    @property
    def num_images(self) -> int:
        return len(self.images)

    @property
    def has_geometry(self) -> bool:
        """Whether box sizes can be read off this table at all.

        False for a version 1 table, and for a version 2 one whose every box
        came from a record with no frame size to divide by.
        """
        return bool(self.gt_w.size) and bool(np.any(self.gt_w >= 0))

    @property
    def num_gt(self) -> int:
        return int(self.gt_image.size)

    @property
    def has_prediction_geometry(self) -> bool:
        """Whether predictions can be placed on the frame at all.

        False for a version 1 or 2 table. Also false for a version 3 one whose
        every record lacked a frame size to normalize against -- the block is
        then present and empty, which is a different sentence to the reader
        than "this eval predates the feature", so the caller checks the version
        separately rather than inferring it from here.
        """
        return bool(self.op_geom_row.size)

    @property
    def has_gt_boxes(self) -> bool:
        """Whether ground-truth boxes can be placed on their frame (version 4)."""
        return self.gt_box.shape[0] == self.num_gt and self.num_gt > 0 \
            and bool(np.any(self.gt_box[:, 0] >= 0))

    @property
    def has_other_class_overlaps(self) -> bool:
        return self.pred_iou_other.size == self.pred_score.size and self.pred_score.size > 0


def _columns(block: dict) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """Prediction columns in descending-score order, and the order itself.

    The order comes back because the sparse geometry block indexes the file's
    rows, not these, and has to be carried across the same permutation.
    """
    score = np.asarray(block["score"], dtype=np.float64)
    order = _stable_score_order(score)
    return (
        np.asarray(block["image"], dtype=np.int64)[order],
        np.asarray(block["class"], dtype=np.int64)[order],
        score[order],
        np.asarray(block["iou"], dtype=np.float64)[order],
        np.asarray(block["gt"], dtype=np.int64)[order],
    ), order


def _geometry(path: str, block: dict, order: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """The block's sparse prediction boxes, remapped onto the sorted columns.

    ``geom.index`` points into the file's row order; every consumer here works
    in descending-score order, so the indices are pushed through the same
    permutation once, at load, rather than at every slice.
    """
    geom = block.get("geom")
    empty = (np.zeros(0, dtype=np.int64), np.zeros((0, 4), dtype=np.float64), 0.0)
    if not isinstance(geom, dict):
        return empty

    index = np.asarray(geom.get("index") or [], dtype=np.int64)
    corners = [np.asarray(geom.get(key) or [], dtype=np.float64)
               for key in ("x0", "y0", "x1", "y1")]
    for key, column in zip(("x0", "y0", "x1", "y1"), corners):
        if column.size != index.size:
            raise ValueError(
                f"{path}: pred.geom.{key} has {column.size} entries but index has "
                f"{index.size} -- the table is truncated or hand-edited.")
    if not index.size:
        return empty
    if int(index.min()) < 0 or int(index.max()) >= order.size:
        raise ValueError(
            f"{path}: pred.geom.index points outside the prediction rows -- "
            f"the table is truncated or hand-edited.")

    # order[i] is the file row that landed at sorted position i, so its inverse
    # takes a file row to where it now lives.
    rank = np.empty(order.size, dtype=np.int64)
    rank[order] = np.arange(order.size, dtype=np.int64)
    rows = rank[index]
    boxes = np.stack(corners, axis=1)

    # Sorted-position order, so a slice can intersect these against a mask with
    # searchsorted rather than a scan.
    shuffle = np.argsort(rows, kind="mergesort")
    return rows[shuffle], boxes[shuffle], float(geom.get("cut") or 0.0)


def _other_columns(path: str, block: dict, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``iou_other``/``gt_other`` in the block's sorted order, or empties."""
    if "iou_other" not in block or "gt_other" not in block:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    iou = np.asarray(block["iou_other"], dtype=np.float64)
    gt = np.asarray(block["gt_other"], dtype=np.int64)
    if iou.size != order.size or gt.size != order.size:
        raise ValueError(
            f"{path}: pred.iou_other/gt_other do not have one entry per prediction "
            f"-- the table is truncated or hand-edited.")
    return iou[order], gt[order]


def _views(path: str, frames: dict, count: int) -> list | None:
    """``frames.views`` as one ``[k, 6]`` array (or ``None``) per image."""
    raw = frames.get("views")
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) != count:
        raise ValueError(f"{path}: frames.views does not have one entry per image.")
    views = []
    for entry in raw:
        if entry is None:
            views.append(None)
            continue
        array = np.asarray(entry, dtype=np.float64).reshape(-1, 6) if entry else np.zeros((0, 6))
        views.append(array)
    return views


def _stable_score_order(scores: np.ndarray) -> np.ndarray:
    """Indices sorting rows by descending score, ties in row order.

    Mergesort on the negated scores: stable, so equal scores keep the order the
    trainer concatenated them in (image order, original order within an image),
    which is the order its own ``argsort(..., stable=True)`` produces.
    """
    return np.argsort(-scores, kind="mergesort")


def _load_table(path: str, _stamp: tuple) -> MatchTable:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    version = data.get("version")
    if version not in SUPPORTED_MATCH_TABLE_VERSIONS:
        raise ValueError(
            f"{path}: match table version {version!r} is not supported by this build."
        )

    (pred_image, pred_class, pred_score, pred_iou, pred_gt), pred_order = _columns(data["pred"])
    pred_iou_other, pred_gt_other = _other_columns(path, data["pred"], pred_order)

    operating = data.get("pred_operating")
    if operating is None:
        op_image, op_class, op_score, op_iou, op_gt = (
            pred_image, pred_class, pred_score, pred_iou, pred_gt)
        op_iou_other, op_gt_other = pred_iou_other, pred_gt_other
        operating_is_ap = True
        geom_row, geom_box, geom_cut = _geometry(path, data["pred"], pred_order)
    else:
        (op_image, op_class, op_score, op_iou, op_gt), op_order = _columns(operating)
        op_iou_other, op_gt_other = _other_columns(path, operating, op_order)
        operating_is_ap = False
        geom_row, geom_box, geom_cut = _geometry(path, operating, op_order)

    gt = data["gt"]
    gt_image = np.asarray(gt["image"], dtype=np.int64)
    gt_class = np.asarray(gt["class"], dtype=np.int64)
    gt_row = np.asarray(gt["row"], dtype=np.int64)
    if "w" in gt and "h" in gt:
        gt_w = np.asarray(gt["w"], dtype=np.float64)
        gt_h = np.asarray(gt["h"], dtype=np.float64)
    else:
        gt_w = np.full(gt_image.size, -1.0)
        gt_h = np.full(gt_image.size, -1.0)
    # The ground-truth columns are read positionally: a short one would pair a
    # class with another box's row and quietly mis-tag every box after it, so
    # check the lengths rather than let zip() walk off the end of the shortest.
    corners = ("x0", "y0", "x1", "y1")
    if all(key in gt for key in corners):
        gt_box = np.stack([np.asarray(gt[key], dtype=np.float64) for key in corners], axis=1) \
            if gt_image.size else np.zeros((0, 4))
    else:
        gt_box = np.zeros((0, 4))
    for name, column in (("class", gt_class), ("row", gt_row),
                         ("w", gt_w), ("h", gt_h)):
        if column.size != gt_image.size:
            raise ValueError(
                f"{path}: gt.{name} has {column.size} entries but gt.image has "
                f"{gt_image.size} -- the table is truncated or hand-edited."
            )
    if gt_box.shape[0] not in (0, gt_image.size):
        raise ValueError(
            f"{path}: gt corners have {gt_box.shape[0]} entries but gt.image has "
            f"{gt_image.size} -- the table is truncated or hand-edited.")

    frames = data.get("frames") or {}
    frame_w = np.asarray(frames.get("w") or [], dtype=np.float64)
    frame_h = np.asarray(frames.get("h") or [], dtype=np.float64)
    if frame_w.size != len(data["images"]) or frame_h.size != len(data["images"]):
        # Absent (an older table) or not one per image: either way the table
        # cannot be trusted to say how big a frame is.
        frame_w = frame_h = np.zeros(0)

    return MatchTable(
        path=Path(path),
        version=int(version),
        iou_thresholds=[float(value) for value in data["iou_thresholds"]],
        score_threshold=float(data["score_threshold"]),
        score_floor=float(data.get("score_floor", data["score_threshold"])),
        backfilled=bool(data.get("backfilled")),
        classes={int(key): (value or str(key)) for key, value in (data.get("classes") or {}).items()},
        images=[str(name) for name in data["images"]],
        gt_image=gt_image, gt_class=gt_class, gt_row=gt_row,
        gt_w=gt_w, gt_h=gt_h,
        pred_image=pred_image, pred_class=pred_class, pred_score=pred_score,
        pred_iou=pred_iou, pred_gt=pred_gt,
        op_image=op_image, op_class=op_class, op_score=op_score,
        op_iou=op_iou, op_gt=op_gt,
        operating_is_ap=operating_is_ap,
        op_geom_row=geom_row, op_geom_box=geom_box, geom_cut=geom_cut,
        frame_w=frame_w, frame_h=frame_h,
        gt_box=gt_box,
        pred_iou_other=pred_iou_other, pred_gt_other=pred_gt_other,
        op_iou_other=op_iou_other, op_gt_other=op_gt_other,
        views=_views(path, frames, len(data["images"])),
    )


@lru_cache(maxsize=16)
def _cached_table(path: str, stamp: tuple) -> MatchTable:
    return _load_table(path, stamp)


def load_table(path: str | Path) -> MatchTable:
    """Parse a match table, memoized on the file's identity.

    Keyed by (path, mtime, size) so a rebuilt table is picked up rather than
    served from the last parse — a backfill writes over the same name.
    """
    path = Path(path)
    stat = path.stat()
    return _cached_table(str(path), (stat.st_mtime_ns, stat.st_size))


@lru_cache(maxsize=4)
def _cached_document(path: str, stamp: tuple) -> dict | None:
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


BOX_MEASURES_FILENAME = "auto_measures.json"


def load_box_measures(labels_dir: str | Path | None) -> dict | None:
    """The box-measure sidecar in a label directory, or None.

    Lives beside the labels rather than beside the images, and for the same
    reason ``annotation_tags.json`` does: its rows are line numbers in *those*
    ``.txt`` files, so it is only meaningful next to them.
    """
    if not labels_dir:
        return None
    path = Path(labels_dir) / BOX_MEASURES_FILENAME
    try:
        stat = path.stat()
    except OSError:
        return None
    document = _cached_document(str(path), (stat.st_mtime_ns, stat.st_size))
    return document if isinstance(document, dict) else None


def load_tag_document(labels_dir: str | Path | None) -> dict | None:
    """The ``annotation_tags.json`` sitting in a label directory, or None.

    Memoized on the file's identity the way :func:`load_table` is, and for the
    same reason at a larger scale: the sidecar for a 13k-image dataset is
    several MB of JSON, and it is now read on every tag-analytics render *and*
    on every keystroke-driven refresh of the evaluate forms' tag panel. Keyed by
    (path, mtime, size) so a re-sync is picked up rather than served stale.

    The cached document is shared between callers, so treat it as read-only --
    every consumer here copies before it changes anything.
    """
    if not labels_dir:
        return None
    path = tag_values.tags_path(labels_dir)
    try:
        stat = path.stat()
    except OSError:
        return None
    return _cached_document(str(path), (stat.st_mtime_ns, stat.st_size))


# --------------------------------------------------------------------------
# Tag masks
# --------------------------------------------------------------------------


def value_labels(raw) -> list[str]:
    """The grouping buckets one stored tag answer belongs to.

    The sidecar keeps each widget's natural type — a list for the four list
    widgets, an int for a rating, a string for free text. Grouping needs one
    vocabulary, so everything becomes strings here, and a multi-select answer
    lands in *every* value it picked: "weather = rain" means rain is among the
    answers, not that rain was the only one.
    """
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(value) for value in raw if str(value)]
    if isinstance(raw, bool):
        return ["yes" if raw else "no"]
    text = str(raw).strip()
    return [text] if text else []


@dataclass
class TagDefinition:
    name: str
    scope: str
    widget: str
    values: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    answered: int = 0
    total: int = 0
    truncated: bool = False

    #: Display name. Empty means "use ``name``"; a computed tag sets it to the
    #: half of its name the reader cares about (``auto:crowding`` -> crowding).
    label: str = ""
    #: Where this tag's answers come from. ``annotator`` was answered by a
    #: person, ``auto`` was measured, ``declared`` is defined on the dataset but
    #: has no answers here at all.
    source: str = "annotator"
    #: ``ok`` when the tag can slice. Anything else is a reason the page prints
    #: instead of a table, so a tag never simply vanishes.
    status: str = "ok"
    status_detail: str = ""
    #: Where a measured tag's buckets were cut, as
    #: ``[{"value", "min", "max", "count", "share"}]``. Printed under the tag,
    #: because a bucket named "low" means nothing without the number behind it.
    cuts: list[dict] = field(default_factory=list)
    unit: str = ""
    #: The bucket unanswered/unmeasured entries land in — UNANSWERED for a tag a
    #: person fills in, UNMEASURED for one a machine does.
    missing_label: str = UNANSWERED
    #: A warning printed *beside* this tag's table rather than instead of it.
    #: Unlike ``status_detail`` the tag still slices fine; what the caution says
    #: is that the slices are not comparable to each other for a reason the
    #: reader cannot see in the numbers. Empty when there is nothing to say.
    caution: str = ""
    #: The measure itself, before it was cut into buckets, aligned with the
    #: population this tag's masks index (images, gt rows or people). Only a
    #: numeric measured tag has one; it is what lets ``tag_curves`` draw the
    #: metric as a function of the measure instead of three bars.
    raw: np.ndarray | None = field(default=None, repr=False)
    #: Where ``raw`` holds a real measurement.
    raw_valid: np.ndarray | None = field(default=None, repr=False)
    #: How ``raw`` reads: ``px`` (whole pixels), ``fraction`` (of the frame,
    #: shown as a percentage), or empty for a plain number.
    x_format: str = ""
    #: What a computed measure is, how it is computed and where it misleads --
    #: the tooltip. Empty for an annotator's tag, which means what it says.
    description: str = ""
    #: The family a computed measure belongs to (``model input``, ``hands``...),
    #: so a page listing two dozen of them can group them.
    group: str = ""

    @property
    def is_frame(self) -> bool:
        return self.scope not in (tag_values.REGION, PERSON_SCOPE)

    @property
    def is_person(self) -> bool:
        return self.scope == PERSON_SCOPE

    @property
    def kind(self) -> str:
        """Which population this tag slices, and so which metrics it supports."""
        if self.is_person:
            return "person"
        return "frame" if self.is_frame else "box"

    @property
    def display(self) -> str:
        return self.label or self.name

    @property
    def usable(self) -> bool:
        """Whether this tag can actually slice anything on this eval."""
        return self.status == "ok" and bool(self.values)


class MaskTable(MutableMapping):
    """``{(tag, value): bool mask}``, where a single-valued tag can be held as
    one code array rather than a mask per value.

    A dataset eval has a few thousand frames, so a mask per value is nothing.
    A video eval scores every frame of every clip -- millions -- and its clip
    tag has a value per clip, so masks per value run to gigabytes (1761 clips x
    4M frames is 7 GB) and took the web worker down. Coded, the tag is one
    ``int32`` per frame and a mask is made only when somebody reads it.

    Reads behave exactly like the dict this replaces; :func:`mask_rows` reads
    a mask at a few rows without making the whole thing.
    """

    def __init__(self, dense=None):
        self._dense: dict = dict(dense or {})
        self._coded: dict[str, tuple[np.ndarray, dict[str, int]]] = {}
        self._groups: dict = {}

    def add_coded(self, name: str, codes: np.ndarray, values: list[str]) -> None:
        """``codes[i]`` is the position in ``values`` row ``i`` holds, -1 for none."""
        self._coded[name] = (codes, {value: code for code, value in enumerate(values)})

    def _code(self, key):
        if key in self._dense:
            return None
        coded = self._coded.get(key[0]) if isinstance(key, tuple) and key else None
        if coded is None or key[1] not in coded[1]:
            return None
        return coded[0], coded[1][key[1]]

    def __getitem__(self, key):
        found = self._code(key)
        if found is not None:
            return found[0] == found[1]
        return self._dense[key]

    def rows(self, key, rows) -> np.ndarray:
        found = self._code(key)
        if found is not None:
            return found[0][rows] == found[1]
        return self._dense[key][rows]

    def __contains__(self, key) -> bool:
        return key in self._dense or self._code(key) is not None

    def __setitem__(self, key, mask) -> None:
        self._dense[key] = mask

    def __delitem__(self, key) -> None:
        del self._dense[key]

    def _coded_keys(self):
        for name, (_codes, values) in self._coded.items():
            for value in values:
                if (name, value) not in self._dense:
                    yield (name, value)

    def __iter__(self):
        yield from self._dense
        yield from self._coded_keys()

    def __len__(self) -> int:
        return len(self._dense) + sum(1 for _ in self._coded_keys())

    def without(self, names) -> "MaskTable":
        out = MaskTable({key: mask for key, mask in self._dense.items() if key[0] not in names})
        out._coded = {name: coded for name, coded in self._coded.items() if name not in names}
        out._groups = self._groups
        return out

    def row_groups(self, name: str, value: str, table: "MatchTable"):
        """``(pred rows, operating rows, gt rows, frame count)`` for one value of
        a coded tag, each ascending; None unless ``(name, value)`` is coded.

        Every value's rows come from one stable sort per column, done on the
        first call for ``name`` and kept for as long as ``table`` keeps its
        columns (a table re-scored at another IoU shares them).
        """
        found = self._code((name, value))
        if found is None:
            return None
        codes, code = found
        columns = (table.pred_image, table.op_image, table.gt_image)
        cached = self._groups.get(name)
        if cached is None or not all(a is b for a, b in zip(cached[0], columns)):
            count = len(self._coded[name][1])

            def split(image_rows):
                row_codes = codes[image_rows]
                order = np.argsort(row_codes, kind="stable")
                bounds = np.searchsorted(row_codes[order], np.arange(count + 1))
                return order, bounds

            pred = split(table.pred_image)
            op = pred if table.operating_is_ap else split(table.op_image)
            gt = split(table.gt_image)
            frames = np.bincount(codes[codes >= 0], minlength=count)
            cached = (columns, pred, op, gt, frames)
            self._groups[name] = cached
        _columns, pred, op, gt, frames = cached

        def rows(split):
            order, bounds = split
            return order[bounds[code]:bounds[code + 1]]

        return rows(pred), rows(op), rows(gt), int(frames[code])

    def __getstate__(self):
        # The row groups are rebuilt on demand, and pin the table's columns.
        return {"_dense": self._dense, "_coded": self._coded}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._groups = {}


def mask_rows(masks, key, rows) -> np.ndarray:
    """``masks[key][rows]`` without making the full mask when ``masks`` can."""
    if isinstance(masks, MaskTable):
        return masks.rows(key, rows)
    return masks[key][rows]


@dataclass
class TagIndex:
    """Boolean masks for every (tag, value) pair, over images and over gt rows."""

    tags: list[TagDefinition]
    image_masks: dict[tuple[str, str], np.ndarray]
    gt_masks: dict[tuple[str, str], np.ndarray]
    person_masks: dict[tuple[str, str], np.ndarray]
    matched_images: int
    unmatched_images: int
    row_mismatches: int
    #: The people these masks index, or None where this eval has none.
    persons: "PersonTable | None" = None
    #: Images the measures sidecar could not be joined to because their basename
    #: occurs under more than one subdirectory. Reported rather than guessed.
    ambiguous_filenames: int = 0
    #: Images whose *box measures* were dropped because the sidecar and the
    #: match table disagree about what sits on a row. Counted for the same
    #: reason ``row_mismatches`` is: a guard that throws a quarter of the
    #: ground truth away must say so, or the buckets it leaves behind read as
    #: a measurement gap instead of a bug.
    box_measure_mismatches: int = 0
    #: Each image's size in pixels, ``-1`` where unknown -- what turns the
    #: table's frame fractions into pixels (see :func:`frame_pixels`).
    frame_w: np.ndarray | None = field(default=None, repr=False)
    frame_h: np.ndarray | None = field(default=None, repr=False)
    #: The scope bar: ``{"options": [...], "applied": summary | None}``, the
    #: options taken from the whole eval so narrowing never hides a choice.
    #: Set by the loader (see :func:`apply_scope`); None where nobody did.
    scope: dict | None = field(default=None, repr=False)

    def tag(self, name: str) -> TagDefinition | None:
        for definition in self.tags:
            if definition.name == name:
                return definition
        return None


def without_tags(index: TagIndex, names) -> TagIndex:
    """``index`` with the tags in ``names`` taken out, masks and all, so no
    curve, bar, table, slice or driver sees them. The reader's choice of what
    to look at; the index itself is left alone."""
    names = set(names)
    if not names:
        return index

    def keep(masks):
        if isinstance(masks, MaskTable):
            return masks.without(names)
        return {key: mask for key, mask in masks.items() if key[0] not in names}

    return replace(index, tags=[d for d in index.tags if d.name not in names],
                   image_masks=keep(index.image_masks), gt_masks=keep(index.gt_masks),
                   person_masks=keep(index.person_masks))


def tercile_buckets(values, valid=None) -> dict:
    """Split a continuous measure into up to three ordered, non-empty buckets.

    Returns ``{"assignment", "labels", "cuts", "degenerate"}``. ``assignment``
    indexes ``labels``, or is ``-1`` where the measure has no value.

    Cuts fall *between* distinct values, never through a tie -- "1 box" cannot
    be simultaneously low and medium. That matters far more than it sounds,
    because the measures worth slicing by are often discrete: on a dataset where
    80% of frames hold exactly one box the 33rd and 66th percentiles are both
    1.0, so a naive tercile leaves the middle bucket empty and the page renders
    a blank row that reads like a bug. Cutting between distinct values instead
    gives low={1}, medium={2}, high={3 or more} -- three populated buckets that
    describe themselves.

    On a genuinely continuous measure every value is distinct, the candidate
    cuts are a fine grid, and this lands where ``np.quantile(v, [1/3, 2/3])``
    lands. So it is the percentile cut generalised to survive ties, not a
    different rule.
    """
    values = np.asarray(values, dtype=np.float64)
    valid = np.ones(values.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    assignment = np.full(values.shape, -1, dtype=np.int8)

    sample = values[valid]
    if sample.size == 0:
        return {"assignment": assignment, "labels": [], "cuts": [], "degenerate": "empty"}

    distinct, counts = np.unique(sample, return_counts=True)
    if distinct.size == 1:
        assignment[valid] = 0
        labels = [TERCILE_LABELS[0]]
        return {
            "assignment": assignment,
            "labels": labels,
            "cuts": [{"value": labels[0], "min": None, "max": float(distinct[0]),
                      "count": int(counts[0]), "share": 1.0}],
            "degenerate": "constant",
        }

    # Cumulative share at each distinct value; a cut "after distinct[i]" puts
    # cum[i] of the population below it, so pick the i closest to each target.
    cum = np.cumsum(counts) / counts.sum()
    low_index = int(np.argmin(np.abs(cum[:-1] - 1.0 / 3.0)))
    remaining = np.arange(low_index + 1, distinct.size - 1)
    if remaining.size:
        high_index = int(remaining[np.argmin(np.abs(cum[remaining] - 2.0 / 3.0))])
        edges = [float(distinct[low_index]), float(distinct[high_index])]
        labels = list(TERCILE_LABELS)
        degenerate = ""
    else:
        # Only one place left to cut. Two named buckets beat three with an empty
        # one in the middle, so skip "medium" rather than render nothing in it.
        edges = [float(distinct[low_index])]
        labels = [TERCILE_LABELS[0], TERCILE_LABELS[-1]]
        degenerate = "two"

    # side="left" makes each edge the inclusive top of its bucket.
    assignment[valid] = np.searchsorted(edges, sample, side="left").astype(np.int8)

    cuts = []
    for position, label in enumerate(labels):
        selected = assignment == position
        count = int(np.count_nonzero(selected))
        cuts.append({
            "value": label,
            "min": edges[position - 1] if position else None,
            "max": edges[position] if position < len(edges) else None,
            "count": count,
            "share": count / int(sample.size),
        })
    return {"assignment": assignment, "labels": labels, "cuts": cuts,
            "degenerate": degenerate}


def _order_values(definition: TagDefinition, declared: list[str]) -> None:
    """Settle a tag's value list: declared options first, then observed ones.

    Declared order is the order the annotator saw the options in, which is the
    order a reader expects the rows in. Anything observed but not declared (an
    option since removed from the tag, a rating, free text) follows, most
    common first, so a free-text tag degrades into its top answers instead of a
    thousand one-image groups.
    """
    seen = set()
    ordered: list[str] = []
    for value in declared:
        value = str(value)
        if value in seen:
            continue
        # A declared option nobody ever picked becomes a zero row rather than
        # nothing at all: "no annotator marked a single frame 'heavy'" is a
        # finding about the labelling job, and dropping it hides it.
        definition.counts.setdefault(value, 0)
        ordered.append(value)
        seen.add(value)

    extras = sorted(
        (value for value in definition.counts
         if value not in seen and value != definition.missing_label),
        key=lambda value: (-definition.counts[value], value),
    )
    limit = MAX_TEXT_VALUES if definition.widget == "text" else len(extras)
    if len(extras) > limit:
        definition.truncated = True
    ordered.extend(extras[:limit])

    if definition.counts.get(definition.missing_label):
        ordered.append(definition.missing_label)
    definition.values = ordered


def _measured_tag(*, name, label, unit, scope, values, valid,
                  absent=None, absent_label="") -> tuple[TagDefinition, dict]:
    """One computed tag: bucket a raw measure and build its masks.

    Measured tags carry no annotator answers, so their "missing" bucket is
    UNMEASURED rather than UNANSWERED -- nobody was asked, so saying the
    annotators skipped these would be the wrong story.

    ``absent`` marks entries the pass *did* look at and found nothing to
    measure, which is a third state and not the same story as either of the
    other two: "the posture model saw no person around this box" is an
    observation, and folding it into "never measured" buries it under whatever
    the pass genuinely skipped. Only entries that are also unbucketed can be
    absent, so the mask can be handed in loosely.
    """
    definition = TagDefinition(
        name=name, scope=scope, widget="radio", label=label,
        source="auto", unit=unit, missing_label=UNMEASURED,
    )
    result = tercile_buckets(values, valid)
    assignment = result["assignment"]
    definition.cuts = result["cuts"]
    definition.total = int(assignment.size)
    definition.raw = np.asarray(values, dtype=np.float64)
    definition.raw_valid = assignment >= 0

    masks: dict[tuple[str, str], np.ndarray] = {}
    ordered: list[str] = []
    for position, bucket in enumerate(result["labels"]):
        mask = assignment == position
        masks[(name, bucket)] = mask
        definition.counts[bucket] = int(np.count_nonzero(mask))
        ordered.append(bucket)

    missing = assignment < 0
    looked_at = int(np.count_nonzero(assignment >= 0))
    if absent is not None and absent_label:
        absent = np.asarray(absent, dtype=bool) & missing
        if bool(absent.any()):
            masks[(name, absent_label)] = absent
            definition.counts[absent_label] = int(np.count_nonzero(absent))
            ordered.append(absent_label)
            # Measured, so it counts as answered -- the pass reported on it.
            looked_at += int(np.count_nonzero(absent))
            missing = missing & ~absent
    definition.answered = looked_at
    if bool(missing.any()):
        masks[(name, UNMEASURED)] = missing
        definition.counts[UNMEASURED] = int(np.count_nonzero(missing))
        ordered.append(UNMEASURED)
    definition.values = ordered

    if result["degenerate"] == "empty":
        definition.status = "no_data"
        definition.status_detail = "Nothing here carries this measure."
    elif result["degenerate"] == "constant":
        # One bucket is not a slice. Say so rather than render a single row
        # holding 100% of the dataset, which looks like a result.
        definition.status = "collapsed"
        definition.status_detail = (
            "Every entry has the same value, so this measure cannot split "
            "this dataset into anything."
        )
    elif result["degenerate"] == "two":
        definition.status_detail = (
            "This measure takes too few distinct values here to cut in three, "
            "so it is split in two."
        )
    return definition, masks


def _crowding_tag(table: MatchTable) -> tuple[TagDefinition, dict]:
    """How many ground-truth boxes share the frame.

    Needs no sidecar and no second pass -- the match table already has one row
    per ground-truth box, so counting them per image is the whole measure. That
    is what lets tag analytics slice an eval of a dataset nobody has tagged.

    A frame with no ground truth counts 0 and stays in the population: it is a
    real frame, it is where false positives live, and folding it into "not
    measured" would hide the most interesting slice on the page.
    """
    counts = np.bincount(table.gt_image, minlength=table.num_images).astype(np.float64)
    return _measured_tag(
        name=CROWDING_TAG, label="crowding",
        unit="ground-truth boxes this eval scored in the frame",
        scope=tag_values.FRAME, values=counts,
        valid=np.ones(counts.shape, dtype=bool),
    )


def frame_pixels(table: MatchTable, measures: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Each image's ``(width, height)`` in pixels, ``-1`` where nobody knows.

    The match table's own record first -- it is the frame the boxes were
    scored on. A table written before it recorded frame sizes falls back to
    the image-measures sidecar, which reads every frame and keeps its size.
    """
    width = np.full(table.num_images, -1.0)
    height = np.full(table.num_images, -1.0)
    if table.frame_w.size == table.num_images:
        width[:] = table.frame_w
        height[:] = table.frame_h
    if measures and bool(np.any((width <= 0) | (height <= 0))):
        by_name, _collisions = _measures_by_basename(measures)
        for index, image in enumerate(table.images):
            if width[index] > 0 and height[index] > 0:
                continue
            entry = by_name.get(image)
            if not isinstance(entry, dict):
                continue
            w, h = entry.get("width"), entry.get("height")
            if isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0:
                width[index], height[index] = float(w), float(h)
    return width, height


BOX_SIZE_PX_UNIT = "the box's linear size in pixels, √(width × height)"
BOX_SIZE_FRACTION_UNIT = "the box's linear size as a fraction of the frame"
BOX_SIDE_UNITS = {
    BOX_WIDTH_TAG: ("the box's width in pixels", "the box's width as a fraction of the frame"),
    BOX_HEIGHT_TAG: ("the box's height in pixels", "the box's height as a fraction of the frame"),
}

NO_FRAME_SIZE_CAUTION = (
    "This eval's frames have no recorded pixel size, so this size is shown as "
    "a fraction of the frame. Run 'Measure image statistics' on the dataset, or "
    "'Build tag analytics data' on the eval, to see it in pixels."
)


def box_pixels(table: MatchTable, frame_w: np.ndarray,
               frame_h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """``(width, height, valid, in_pixels)`` per ground-truth box.

    Pixels where any frame in the eval has a known size, else fractions of the
    frame for every box -- never a mix, which could not share an axis.
    """
    known = (table.gt_w >= 0) & (table.gt_h >= 0)
    width = np.clip(table.gt_w, 0.0, None)
    height = np.clip(table.gt_h, 0.0, None)
    if table.num_gt:
        sized = known & (frame_w[table.gt_image] > 0) & (frame_h[table.gt_image] > 0)
        if bool(sized.any()):
            return (np.round(width * frame_w[table.gt_image]),
                    np.round(height * frame_h[table.gt_image]), sized, True)
    return width, height, known, False


PERSON_SIZE_PX_UNIT = "the person's linear size in pixels, √(width × height)"
PERSON_SIZE_FRACTION_UNIT = "the person's area as a fraction of the frame"


def _person_size_tag(*, scope, ratios, valid, image, frame_w, frame_h,
                     absent=None, absent_label="") -> tuple[TagDefinition, dict]:
    """person size, in pixels like box size wherever the frame's size is known.

    The sidecar stores the person's area as a fraction of the frame; times the
    frame's own area that is the area in pixels, and its root the same linear
    size box size uses -- so "a 40 px person" reads on the same axis as "a
    40 px box". Where no frame has a known size, falls back to the fraction and
    says so, as box size does.
    """
    ratios = np.asarray(ratios, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    in_pixels = False
    values = ratios
    if ratios.size and frame_w is not None and frame_w.size:
        sized = valid & (frame_w[image] > 0) & (frame_h[image] > 0)
        if bool(sized.any()):
            area = np.clip(ratios, 0.0, None) * frame_w[image] * frame_h[image]
            values, valid, in_pixels = np.round(np.sqrt(area)), sized, True
    definition, masks = _measured_tag(
        name=PERSON_SIZE_TAG, label="person size",
        unit=PERSON_SIZE_PX_UNIT if in_pixels else PERSON_SIZE_FRACTION_UNIT,
        scope=scope, values=values, valid=valid,
        absent=absent, absent_label=absent_label)
    definition.x_format = "px" if in_pixels else "fraction"
    if not in_pixels and valid.any():
        definition.caution = NO_FRAME_SIZE_CAUTION
    return definition, masks


def _box_shape_tags(table: MatchTable, frame_w: np.ndarray,
                    frame_h: np.ndarray) -> tuple[list[TagDefinition], dict]:
    """How big each ground-truth box is: its size, its width and its height.

    Size is the linear size (sqrt of the area), not the area: halving a box's
    size should read as half, and area falls by four. But one number hides the
    shape -- a 20 x 200 box and a 63 x 63 one have the same size -- so width
    and height are tags of their own too.

    Pixels rather than a fraction of the frame because "under 32 px" means the
    same thing on every dataset, "under 5% of the frame" does not. Whole
    pixels: finer is noise. Where no frame in the eval has a known size, falls
    back to the fraction and says so, rather than dropping tags that slice fine.
    """
    width, height, valid, in_pixels = box_pixels(table, frame_w, frame_h)
    size = np.round(np.sqrt(width * height)) if in_pixels else np.sqrt(width * height)
    measures = [
        (BOX_SIZE_TAG, "box size", BOX_SIZE_PX_UNIT if in_pixels else BOX_SIZE_FRACTION_UNIT, size),
        (BOX_WIDTH_TAG, "box width", BOX_SIDE_UNITS[BOX_WIDTH_TAG][0 if in_pixels else 1], width),
        (BOX_HEIGHT_TAG, "box height", BOX_SIDE_UNITS[BOX_HEIGHT_TAG][0 if in_pixels else 1], height),
    ]
    definitions, masks = [], {}
    for name, label, unit, values in measures:
        definition, tag_masks = _measured_tag(
            name=name, label=label, unit=unit, scope=tag_values.REGION,
            values=values, valid=valid)
        definition.x_format = "px" if in_pixels else "fraction"
        if not in_pixels and valid.any():
            definition.caution = NO_FRAME_SIZE_CAUTION
        definitions.append(definition)
        masks.update(tag_masks)
    return definitions, masks


#: Why a computed tag is not available, in the operator's terms -- each names
#: the action that fixes it rather than only the artifact that is missing.
NO_BOX_MEASURES_DETAIL = (
    "The boxes in this label set have not been measured. Run 'Measure box "
    "statistics' -- it runs a person detector and the posture engine over the "
    "frames once, and every eval scored against these labels picks it up."
)

NO_MEASURES_DETAIL = (
    "This dataset's images have not been measured. Run 'Measure image "
    "statistics' on the dataset -- one pass over the frames, no GPU and no "
    "re-inference, and every eval of it (including ones already finished) picks "
    "the result up."
)

NO_GEOMETRY_DETAIL = (
    "This eval's match table records no box geometry (it predates it). Select "
    "the eval and run 'Build tag analytics data' -- it rebuilds the table "
    "from the predictions already on disk, with no GPU and no re-inference."
)


DECLARED_NOT_SYNCED_DETAIL = (
    "Defined on this dataset, but absent from the tag answers this eval scored "
    "against -- it was added or renamed after the last sync. Push the tags to "
    "the annotator's projects and sync them."
)

NO_ANSWERS_DETAIL = (
    "Synced, but no image this eval scored carries an answer for it yet."
)


@dataclass
class ClassAlias:
    """How a dataset's own class ids land in the class space an eval scored in.

    The two sidecars written beside a label set — ``annotation_tags.json`` and
    ``auto_measures.json`` — record each box's class the way the *dataset*
    numbers it: the first field of the label line, an index into
    ``classes.txt``. A match table records it the way the *eval* numbers it,
    and those are different spaces whenever the eval carried a ``class_map``.
    Scoring a four-class weapon set (handgun, rifle, knife, bat) against a
    one-class model collapses handgun and rifle onto ``gun`` = 0 and drops the
    other two, so the sidecar says 1 where the table says 0 for every rifle.

    A drift guard comparing those two numbers directly reads an entire class as
    a relabel and throws its frames away — silently, and not at random, because
    the discarded set *is* a class. This is the translation that stops it.

    ``by_name`` is preferred over ``by_id`` where the sidecar records a name,
    because it survives someone reordering ``classes.txt`` after the pass ran.
    A class the eval dropped maps to ``None``: present in the dataset, absent
    from the eval, and so never legitimately on a scored row.
    """

    by_id: dict[int, int | None] = field(default_factory=dict)
    by_name: dict[str, int | None] = field(default_factory=dict)
    #: Source class id -> the dataset's own name for it, for labelling the
    #: source-class tag's buckets.
    names: dict[int, str] = field(default_factory=dict)

    def eval_class(self, box: dict) -> tuple[bool, int | None]:
        """``(recognised, eval class id)`` for one sidecar box.

        ``recognised`` is False for a class this alias has never heard of —
        the dataset's classes.txt has changed since the sidecar was written —
        which is a caller's cue to fall back rather than to assert drift.
        """
        name = box.get("class_name")
        if name is not None and str(name) in self.by_name:
            return True, self.by_name[str(name)]
        try:
            raw = int(box.get("class_id", -1))
        except (TypeError, ValueError):
            return False, None
        if raw in self.by_id:
            return True, self.by_id[raw]
        return False, None

    def source_name(self, box: dict) -> str | None:
        """The dataset's own name for this box's class, if it is known here."""
        name = box.get("class_name")
        if name is not None and str(name) in self.by_name:
            return str(name)
        try:
            return self.names.get(int(box.get("class_id", -1)))
        except (TypeError, ValueError):
            return None

    def scored_names(self) -> list[str]:
        """Dataset class names this eval actually scored, in classes.txt order."""
        return [name for class_id, name in sorted(self.names.items())
                if self.by_name.get(name) is not None]


def build_class_alias(class_map: dict | None, source_classes, eval_classes: dict):
    """A :class:`ClassAlias` from an eval's class map, or None.

    ``source_classes`` is the dataset's ``classes.txt`` in file order,
    ``eval_classes`` the match table's ``{id: name}`` — the *final* eval space,
    after both the class map and the narrowing to what the model can predict,
    which is why it is read off the table rather than recomputed here.

    Mirrors ``metrics.apply_class_map``: a name the map does not mention passes
    through unchanged, and one mapped to null/"" is dropped. Returns None when
    there is not enough to translate with, which leaves the joins comparing raw
    ids — what they did before, and correct whenever the eval did not remap.
    """
    if not source_classes or not eval_classes:
        return None
    mapping = {str(key): value for key, value in (class_map or {}).items()}
    eval_ids = {str(name): int(class_id) for class_id, name in eval_classes.items()}

    alias = ClassAlias()
    for raw_id, raw_name in enumerate(source_classes):
        raw_name = str(raw_name)
        mapped = mapping.get(raw_name, raw_name)
        target = None if mapped is None or str(mapped) == "" else eval_ids.get(str(mapped))
        alias.by_id[raw_id] = target
        alias.by_name[raw_name] = target
        alias.names[raw_id] = raw_name
    return alias


def _class_agrees(alias, box: dict, gt_class) -> bool:
    """Whether a sidecar row still describes the box the match table has there.

    The drift check, in one place because both sidecar joins need it and only
    one of them used to be right about what it was comparing.
    """
    if alias is not None:
        recognised, eval_class = alias.eval_class(box)
        if recognised:
            return eval_class is not None and int(eval_class) == int(gt_class)
    # No alias, or a class the alias does not know: compare the ids as they
    # stand. Exactly the old behaviour, which is right whenever the eval scored
    # the dataset's classes as they are.
    try:
        return int(box.get("class_id", -1)) == int(gt_class)
    except (TypeError, ValueError):
        return False


def _measures_by_basename(document: dict) -> tuple[dict, set]:
    """The sidecar's per-image values, keyed the only way a table can join.

    The sidecar keys by path relative to the images directory, because that is
    what uniquely identifies a frame; a match table records only basenames
    (``metrics.match_table`` stores ``Path(name).name``). A basename that occurs
    under two subdirectories therefore cannot be attributed to either, so the
    producer lists those and they are refused here rather than guessed at --
    the same posture the per-box row check takes.
    """
    collisions = set(document.get("basename_collisions") or [])
    by_name = {}
    for relative, values in (document.get("images") or {}).items():
        name = str(relative).rsplit("/", 1)[-1]
        if name not in collisions:
            by_name[name] = values
    return by_name, collisions


def _categorical_tag(*, name, label, scope, values, choices, total) -> tuple:
    """A measured tag whose values are named outcomes rather than a range."""
    definition = TagDefinition(
        name=name, label=label, scope=scope, widget="radio",
        source="auto", missing_label=UNMEASURED)
    definition.total = int(total)
    definition.answered = sum(1 for value in values if value is not None)

    masks = {}
    for choice in choices:
        mask = np.array([value == choice for value in values], dtype=bool)
        masks[(name, choice)] = mask
        definition.counts[choice] = int(np.count_nonzero(mask))
    missing = np.array([value is None for value in values], dtype=bool)
    if bool(missing.any()):
        masks[(name, UNMEASURED)] = missing
        definition.counts[UNMEASURED] = int(np.count_nonzero(missing))

    _order_values(definition, [str(choice) for choice in choices])
    if definition.answered == 0:
        definition.status = "no_data"
        definition.status_detail = "Nothing here carries this measure."
    elif sum(1 for value in definition.values if definition.counts.get(value)) < 2:
        # Same reason _measured_tag refuses a constant measure: a single row
        # holding the whole population looks like a result and is not one.
        definition.status = "collapsed"
        definition.status_detail = (
            "Every entry has the same value, so this measure cannot split "
            "this dataset into anything."
        )
    return definition, masks


def _box_measure_tags(table: MatchTable, document: dict,
                     alias=None, frame_w: np.ndarray | None = None,
                     frame_h: np.ndarray | None = None) -> tuple[list, dict, int]:
    """Box-scope tags from the box-measure sidecar.

    Joined on (image, row) and checked against the class recorded beside the
    row -- the same drift guard the annotation-tag join uses, for the same
    reason: a relabel moves the rows under the sidecar, and attributing a pose
    to the box that now sits on that line is worse than attributing none.

    The check goes through ``alias`` because the two files number classes in
    different spaces once the eval carries a class map; see :class:`ClassAlias`
    for what comparing them raw does to a collapsed taxonomy.
    """
    gt_position = {
        (int(image), int(row)): position
        for position, (image, row) in enumerate(zip(table.gt_image, table.gt_row))
    }
    image_index = {name: index for index, name in enumerate(table.images)}

    poses: list = [None] * table.num_gt
    source_names: list = [None] * table.num_gt
    ratios = np.zeros(table.num_gt, dtype=np.float64)
    ratio_valid = np.zeros(table.num_gt, dtype=bool)
    geometry = {key: (np.zeros(table.num_gt, dtype=np.float64),
                      np.zeros(table.num_gt, dtype=bool))
                for _tag, key, _label, _unit in POSE_GEOMETRY_TAGS}
    mismatches = 0

    for filename, entry in (document.get("images") or {}).items():
        index = image_index.get(filename)
        if index is None:
            continue
        boxes = entry.get("boxes") or []
        positions, drifted = [], False
        for box in boxes:
            position = gt_position.get((index, int(box.get("row", -1))))
            if position is None or not _class_agrees(alias, box, table.gt_class[position]):
                drifted = position is not None or drifted
                positions.append(None)
                continue
            positions.append(position)
        if drifted:
            mismatches += 1
            continue
        for box, position in zip(boxes, positions):
            if position is None:
                continue
            if alias is not None:
                source_names[position] = alias.source_name(box)
            values = box.get("values") or {}
            pose = values.get("pose")
            if pose:
                poses[position] = str(pose)
            ratio = values.get("person size ratio")
            if isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
                ratios[position] = float(ratio)
                ratio_valid[position] = True
            for key, (measured, valid) in geometry.items():
                value = values.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    measured[position] = float(value)
                    valid[position] = True

    declared = []
    for measure in (document.get("measures") or []):
        if measure.get("name") == "pose":
            declared = [str(choice) for choice in (measure.get("choices") or [])]
    if not declared:
        declared = sorted({pose for pose in poses if pose})

    definitions, masks = [], {}
    pose_definition, pose_masks = _categorical_tag(
        name=POSE_TAG, label="pose", scope=tag_values.REGION,
        values=poses, choices=declared, total=table.num_gt)
    definitions.append(pose_definition)
    masks.update(pose_masks)

    # A box the pass looked at and found nobody around has no person to
    # measure, which is not the same as one the pass never reached. ``pose``
    # keeps the two apart because the producer declares NO_PERSON as a choice;
    # person size has only a number, so it is told which boxes were looked at.
    no_person = np.array([pose == NO_PERSON for pose in poses], dtype=bool)
    size_definition, size_masks = _person_size_tag(
        scope=tag_values.REGION, ratios=ratios, valid=ratio_valid,
        image=table.gt_image, frame_w=frame_w, frame_h=frame_h,
        absent=no_person, absent_label=NO_PERSON)
    definitions.append(size_definition)
    masks.update(size_masks)

    # The posture angles behind each pose. A box whose person the engine saw
    # but whose hips it could not is unmeasured, not upright: the value is left
    # out by the producer, so ``valid`` is false there rather than a zero.
    declared_measures = _declared_names(document.get("measures"))
    for tag, key, label, unit in POSE_GEOMETRY_TAGS:
        if key not in declared_measures:
            continue
        values, valid = geometry[key]
        definition, tag_masks = _measured_tag(
            name=tag, label=label, unit=unit, scope=tag_values.REGION,
            values=values, valid=valid, absent=no_person, absent_label=NO_PERSON)
        definitions.append(definition)
        masks.update(tag_masks)

    # The dataset's own class per box. Only meaningful against an alias: the
    # sidecar's raw ids mean nothing without the classes.txt they index into,
    # and without a class map this tag is the eval's own per-class breakdown
    # under a second name.
    if alias is not None:
        scored = alias.scored_names()
        class_definition, class_masks = _categorical_tag(
            name=SOURCE_CLASS_TAG, label="source class", scope=tag_values.REGION,
            values=source_names, choices=scored, total=table.num_gt)
        definitions.append(class_definition)
        masks.update(class_masks)
    return definitions, masks, mismatches


def _declared_names(measures) -> set:
    """The measure names a sidecar says it records -- what a missing value means.

    A name the producer declares and a row leaves out is "not measured on this
    one"; a name it never declares is "this pass predates the measure", which
    the page reports as a re-run rather than as an empty curve.
    """
    return {str(measure.get("name")) for measure in (measures or [])
            if isinstance(measure, dict)}


def _person_measure_tags(persons, frame_w: np.ndarray | None = None,
                         frame_h: np.ndarray | None = None) -> tuple[list, dict]:
    """pose and person size, over people instead of over the boxes on them.

    The same two measures the box-scope builder produces, keyed to a different
    population -- and that change of population is the whole point. A box-scope
    pose tag can only describe people who were carrying something worth
    labelling; this one has a row for everybody the pass saw, which is what a
    false alarm and a correct rejection need in order to exist.
    """
    definitions, masks = [], {}

    pose_definition, pose_masks = _categorical_tag(
        name=POSE_TAG, label="pose", scope=PERSON_SCOPE,
        values=persons.pose, choices=persons.poses_declared, total=persons.count)
    definitions.append(pose_definition)
    masks.update(pose_masks)

    size_definition, size_masks = _person_size_tag(
        scope=PERSON_SCOPE, ratios=persons.size, valid=persons.size > 0,
        image=persons.image, frame_w=frame_w, frame_h=frame_h)
    definitions.append(size_definition)
    masks.update(size_masks)

    for tag, key, label, unit in POSE_GEOMETRY_TAGS:
        if key not in persons.geometry:
            continue
        values, valid = persons.geometry[key]
        definition, tag_masks = _measured_tag(
            name=tag, label=label, unit=unit, scope=PERSON_SCOPE,
            values=values, valid=valid)
        definitions.append(definition)
        masks.update(tag_masks)
    return definitions, masks


def _image_measure_tags(table: MatchTable, document: dict) -> tuple[list, dict, int]:
    """Frame tags for every measure the sidecar carries."""
    by_name, collisions = _measures_by_basename(document)
    ambiguous = sum(1 for name in table.images if name in collisions)

    definitions, masks = [], {}
    entries = (document.get("images") or {}).values()
    for name, key, label, unit in IMAGE_MEASURE_TAGS:
        if not any(isinstance(entry, dict) and key in entry for entry in entries):
            # A sidecar written before this measure existed: say so, rather than
            # print a tag whose every frame is "not measured".
            definitions.append(TagDefinition(
                name=name, label=label, scope=tag_values.FRAME, widget="radio",
                source="auto", unit=unit, missing_label=UNMEASURED,
                status="unavailable", status_detail=NO_FRAME_QUALITY_DETAIL,
                description=IMAGE_MEASURE_DESCRIPTIONS.get(name, ""), group="frame quality"))
            continue
        values = np.zeros(table.num_images, dtype=np.float64)
        valid = np.zeros(table.num_images, dtype=bool)
        for index, image in enumerate(table.images):
            entry = by_name.get(image)
            value = entry.get(key) if isinstance(entry, dict) else None
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values[index] = float(value)
                valid[index] = True
        definition, measure_masks = _measured_tag(
            name=name, label=label, unit=unit, scope=tag_values.FRAME,
            values=values, valid=valid)
        definition.description = IMAGE_MEASURE_DESCRIPTIONS.get(name, "")
        definition.group = "frame quality"
        definitions.append(definition)
        masks.update(measure_masks)
        if key == "colourfulness":
            modes = [None if not ok else
                     ("monochrome" if value < MONOCHROME_COLOURFULNESS else "colour")
                     for value, ok in zip(values, valid)]
            mode, mode_masks = _categorical_tag(
                name=COLOUR_MODE_TAG, label="colour mode", scope=tag_values.FRAME,
                values=modes, choices=["colour", "monochrome"], total=table.num_images)
            mode.description = (
                f"Monochrome where colourfulness is under {MONOCHROME_COLOURFULNESS:g}: "
                "IR night mode, a monochrome camera, or a colourless scene -- the pixels "
                "alone cannot tell which.")
            mode.group = "frame quality"
            definitions.append(mode)
            masks.update(mode_masks)
    return definitions, masks, ambiguous


def _image_source_tags(table: MatchTable, sources: dict | None) -> tuple[list, dict]:
    """The source-dataset tag, and the merge-path tag when any frame was re-merged.

    ``sources`` is ``{image basename: chain}``, origin first. Joined by
    basename like every other frame sidecar; a pooled table's
    ``position/name`` images do not join and land in "not measured".
    """
    if not sources:
        return [TagDefinition(
            name=SOURCE_DATASET_TAG, label="source dataset", scope=tag_values.FRAME,
            widget="radio", source="auto", missing_label=UNMEASURED,
            status="unavailable", status_detail=NO_IMAGE_SOURCES_DETAIL)], {}

    chains = [sources.get(image) for image in table.images]
    origins = [chain[0] if chain else None for chain in chains]
    definitions, masks = [], {}
    definition, origin_masks = _categorical_tag(
        name=SOURCE_DATASET_TAG, label="source dataset", scope=tag_values.FRAME,
        values=origins, choices=sorted({o for o in origins if o is not None}),
        total=table.num_images)
    definitions.append(definition)
    masks.update(origin_masks)

    if any(chain and len(chain) > 1 for chain in chains):
        paths = [" → ".join(chain) if chain else None for chain in chains]
        definition, path_masks = _categorical_tag(
            name=MERGE_PATH_TAG, label="merge path", scope=tag_values.FRAME,
            values=paths, choices=sorted({p for p in paths if p is not None}),
            total=table.num_images)
        definitions.append(definition)
        masks.update(path_masks)
    return definitions, masks


def _dataset_folder_tag(table: MatchTable, sources: dict | None,
                        dataset_folders: dict | None, dataset_name: str) -> tuple[list, dict]:
    """The console folder each frame's dataset is filed in.

    ``dataset_folders`` is ``{dataset name: folder path}`` for the filed
    datasets; None means the caller has no folders to offer, and the tag is
    left out. A frame with a source chain takes its origin's folder. A frame
    without one takes the eval's own dataset's folder -- but only when the
    dataset references no sources at all: inside a merge, a frame with no
    chain has an unknown origin, and the merge's own folder would misfile it.
    """
    if dataset_folders is None:
        return [], {}
    values = []
    for image in table.images:
        chain = (sources or {}).get(image)
        origin = chain[0] if chain else (dataset_name if not sources else None)
        if not origin:
            values.append(None)
        else:
            values.append(dataset_folders.get(origin) or NO_FOLDER)
    definition, masks = _categorical_tag(
        name=DATASET_FOLDER_TAG, label="dataset folder", scope=tag_values.FRAME,
        values=values, choices=sorted({v for v in values if v is not None}),
        total=table.num_images)
    definition.description = (
        "The folder the frame's dataset is filed in on the console's Datasets "
        "list. For a merged dataset this is each source dataset's folder.")
    return [definition], masks


def subset_table(table: MatchTable, keep_images: np.ndarray) -> MatchTable:
    """The same table restricted to some of its images.

    Exact, not an approximation: matching is per image, so dropping images
    changes no surviving prediction's verdict (see the match table's
    docstring). Rows keep their descending-score order, so nothing is
    re-sorted; only the image and ground-truth indices are renumbered.
    """
    keep_images = np.asarray(keep_images, dtype=bool)
    image_map = np.full(table.num_images, -1, dtype=np.int64)
    image_map[keep_images] = np.arange(int(np.count_nonzero(keep_images)))

    keep_gt = keep_images[table.gt_image] if table.num_gt else np.zeros(0, dtype=bool)
    gt_map = np.full(table.num_gt, -1, dtype=np.int64)
    gt_map[keep_gt] = np.arange(int(np.count_nonzero(keep_gt)))

    def rows(image, klass, score, iou, gt):
        keep = keep_images[image] if image.size else np.zeros(0, dtype=bool)
        return keep, (image_map[image[keep]], klass[keep], score[keep], iou[keep],
                      np.where(gt[keep] >= 0, gt_map[np.clip(gt[keep], 0, None)], -1))

    def others(keep, iou, gt):
        if iou.size != keep.size:
            return np.zeros(0), np.zeros(0, dtype=np.int64)
        return iou[keep], np.where(gt[keep] >= 0, gt_map[np.clip(gt[keep], 0, None)], -1)

    pred_keep, pred = rows(table.pred_image, table.pred_class, table.pred_score,
                           table.pred_iou, table.pred_gt)
    if table.operating_is_ap:
        op_keep, op = pred_keep, pred
    else:
        op_keep, op = rows(table.op_image, table.op_class, table.op_score,
                           table.op_iou, table.op_gt)

    # Geometry rows are positions into the operating columns: renumber them
    # the same way, dropping those whose prediction went.
    op_position = np.full(op_keep.size, -1, dtype=np.int64)
    op_position[op_keep] = np.arange(int(np.count_nonzero(op_keep)))
    geom_keep = op_keep[table.op_geom_row] if table.op_geom_row.size else np.zeros(0, dtype=bool)

    has_frames = table.frame_w.size == table.num_images
    pred_iou_other, pred_gt_other = others(pred_keep, table.pred_iou_other, table.pred_gt_other)
    op_iou_other, op_gt_other = others(op_keep, table.op_iou_other, table.op_gt_other)
    return replace(
        table,
        images=[name for name, keep in zip(table.images, keep_images) if keep],
        gt_image=image_map[table.gt_image[keep_gt]], gt_class=table.gt_class[keep_gt],
        gt_row=table.gt_row[keep_gt], gt_w=table.gt_w[keep_gt], gt_h=table.gt_h[keep_gt],
        pred_image=pred[0], pred_class=pred[1], pred_score=pred[2],
        pred_iou=pred[3], pred_gt=pred[4],
        op_image=op[0], op_class=op[1], op_score=op[2], op_iou=op[3], op_gt=op[4],
        op_geom_row=op_position[table.op_geom_row[geom_keep]],
        op_geom_box=table.op_geom_box[geom_keep],
        frame_w=table.frame_w[keep_images] if has_frames else np.zeros(0),
        frame_h=table.frame_h[keep_images] if has_frames else np.zeros(0),
        gt_box=table.gt_box[keep_gt] if table.gt_box.shape[0] == table.num_gt else np.zeros((0, 4)),
        pred_iou_other=pred_iou_other, pred_gt_other=pred_gt_other,
        op_iou_other=op_iou_other, op_gt_other=op_gt_other,
        views=None if table.views is None else
        [views for views, keep in zip(table.views, keep_images) if keep],
        claims={}, cache={},
    )


def ignore_boxes(table: MatchTable, keep_gt: np.ndarray) -> tuple[MatchTable, int]:
    """The table with the ground-truth rows outside ``keep_gt`` *ignored*, and
    how many prediction rows that took out.

    COCO's rule for an area range, applied to any box condition: a box outside
    the scope leaves the ground truth, and so does every prediction that found
    it -- it counts neither as a hit nor as a false alarm. A prediction that
    overlaps such a box by less than the eval's lowest IoU threshold is not
    "on" it and stays, a false alarm as before; so does every prediction that
    found no box at all, because a false alarm carries no box tag to filter by.

    Exact in the same way :func:`subset_table` is: matching is per box, rows
    are already in score order, and a surviving prediction's best box (and
    IoU with it) is unchanged, so nothing is re-matched.
    """
    keep_gt = np.asarray(keep_gt, dtype=bool)
    if keep_gt.all():
        return table, 0
    gt_map = np.full(table.num_gt, -1, dtype=np.int64)
    gt_map[keep_gt] = np.arange(int(np.count_nonzero(keep_gt)))
    cut = min(table.iou_thresholds) if table.iou_thresholds else 0.5

    def keep_rows(iou, gt):
        if not gt.size:
            return np.zeros(0, dtype=bool)
        on_dropped = (gt >= 0) & ~keep_gt[np.clip(gt, 0, None)] & (iou >= cut)
        return ~on_dropped

    def remap(gt):
        # A surviving row may still point at a dropped box (it overlapped it
        # too little to be ignored): it is a plain false alarm now, matched to
        # nothing, which is what -1 already means.
        return np.where(gt >= 0, gt_map[np.clip(gt, 0, None)], -1)

    def others(keep, iou, gt):
        if iou.size != keep.size:
            return np.zeros(0), np.zeros(0, dtype=np.int64)
        return iou[keep], remap(gt[keep])

    pred_keep = keep_rows(table.pred_iou, table.pred_gt)
    op_keep = pred_keep if table.operating_is_ap else keep_rows(table.op_iou, table.op_gt)

    def rows(keep, image, klass, score, iou, gt):
        new_gt = remap(gt[keep])
        new_iou = np.where(new_gt >= 0, iou[keep], 0.0)
        return image[keep], klass[keep], score[keep], new_iou, new_gt

    pred = rows(pred_keep, table.pred_image, table.pred_class, table.pred_score,
                table.pred_iou, table.pred_gt)
    op = pred if table.operating_is_ap else rows(op_keep, table.op_image, table.op_class,
                                                  table.op_score, table.op_iou, table.op_gt)
    op_position = np.full(op_keep.size, -1, dtype=np.int64)
    op_position[op_keep] = np.arange(int(np.count_nonzero(op_keep)))
    geom_keep = op_keep[table.op_geom_row] if table.op_geom_row.size else np.zeros(0, dtype=bool)
    pred_iou_other, pred_gt_other = others(pred_keep, table.pred_iou_other, table.pred_gt_other)
    op_iou_other, op_gt_other = others(op_keep, table.op_iou_other, table.op_gt_other)
    dropped = int(np.count_nonzero(~pred_keep))
    return replace(
        table,
        gt_image=table.gt_image[keep_gt], gt_class=table.gt_class[keep_gt],
        gt_row=table.gt_row[keep_gt], gt_w=table.gt_w[keep_gt], gt_h=table.gt_h[keep_gt],
        gt_box=table.gt_box[keep_gt] if table.gt_box.shape[0] == table.num_gt else np.zeros((0, 4)),
        pred_image=pred[0], pred_class=pred[1], pred_score=pred[2], pred_iou=pred[3], pred_gt=pred[4],
        op_image=op[0], op_class=op[1], op_score=op[2], op_iou=op[3], op_gt=op[4],
        op_geom_row=op_position[table.op_geom_row[geom_keep]],
        op_geom_box=table.op_geom_box[geom_keep],
        pred_iou_other=pred_iou_other, pred_gt_other=pred_gt_other,
        op_iou_other=op_iou_other, op_gt_other=op_gt_other,
        claims={}, cache={},
    ), dropped


# ------------------------------------------------------------------ scope
# "Take exactly this section of the eval": a list of conditions, ANDed, that
# narrows the whole page before any tag is built -- the general form of
# ``?source=``. See :func:`apply_scope`.

SCOPE_OPS = ("=", "!=", "in", ">", ">=", "<", "<=", "between")
_NUMERIC_OPS = {">", ">=", "<", "<=", "between"}
#: Tags that only restate another one (the merge path and folder say what
#: the source dataset says, at a different grain) -- still offered, but last.
_SCOPE_LAST = {MERGE_PATH_TAG, DATASET_FOLDER_TAG}


class ScopeError(ValueError):
    """A scope condition this eval cannot apply, in words for the page."""


def parse_scope(raw) -> list[tuple[str, str, object]]:
    """``[[tag, op, value], ...]`` from JSON (or already parsed), checked for shape.

    Whether the tag exists and the op suits it is :func:`scope_masks`'s job,
    which has the index to ask.
    """
    if raw in (None, "", []):
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ScopeError(f"scope is not valid JSON: {exc}") from exc
    if not isinstance(raw, list):
        raise ScopeError("scope must be a list of [tag, op, value] conditions")
    out = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ScopeError(f"a scope condition is [tag, op, value], not {item!r}")
        tag, op, value = str(item[0]), str(item[1]), item[2]
        if op not in SCOPE_OPS:
            raise ScopeError(f"unknown scope operator {op!r} (use one of {', '.join(SCOPE_OPS)})")
        if op in _NUMERIC_OPS:
            try:
                value = ([float(value[0]), float(value[1])] if op == "between"
                         else float(value))
            except (TypeError, ValueError, IndexError) as exc:
                raise ScopeError(f"{tag} {op} needs a number"
                                 + (" pair" if op == "between" else "")) from exc
        elif op == "in":
            if not isinstance(value, (list, tuple)) or not value:
                raise ScopeError(f"{tag} in needs a non-empty list of values")
            value = [str(v) for v in value]
        else:
            value = str(value)
        out.append((tag, op, value))
    return out


def _numeric_mask(definition: TagDefinition, op: str, value) -> np.ndarray:
    raw = np.asarray(definition.raw, dtype=np.float64)
    valid = (np.asarray(definition.raw_valid, dtype=bool) if definition.raw_valid is not None
             else np.isfinite(raw))
    with np.errstate(invalid="ignore"):
        if op == ">":
            hit = raw > value
        elif op == ">=":
            hit = raw >= value
        elif op == "<":
            hit = raw < value
        elif op == "<=":
            hit = raw <= value
        else:
            lo, hi = sorted(value)
            hit = (raw >= lo) & (raw <= hi)
    return hit & valid


def scope_masks(table: MatchTable, index: TagIndex,
                conditions) -> tuple[np.ndarray, np.ndarray]:
    """``(image mask, gt mask)`` the conditions select, before either narrows the other."""
    image_mask = np.ones(table.num_images, dtype=bool)
    gt_mask = np.ones(table.num_gt, dtype=bool)
    for tag, op, value in conditions:
        definition = index.tag(tag)
        if definition is None or not definition.usable:
            raise ScopeError(f"this eval has no usable tag {tag!r} to scope by")
        if definition.is_person:
            raise ScopeError(f"{definition.display} describes people, which cannot scope "
                             "the eval's frames or boxes")
        masks = index.image_masks if definition.is_frame else index.gt_masks
        size = table.num_images if definition.is_frame else table.num_gt
        if op in _NUMERIC_OPS:
            if definition.raw is None or np.asarray(definition.raw).size != size:
                raise ScopeError(f"{definition.display} is not a measured number; "
                                 "scope it with = / ≠ / in")
            hit = _numeric_mask(definition, op, value)
        else:
            wanted = value if op == "in" else [value]
            hit = np.zeros(size, dtype=bool)
            for one in wanted:
                mask = masks.get((tag, one))
                if mask is None:
                    raise ScopeError(f"{definition.display} has no value {one!r} on this eval")
                hit |= mask
            if op == "!=":
                hit = ~hit
        if definition.is_frame:
            image_mask &= hit
        else:
            gt_mask &= hit
    return image_mask, gt_mask


def scope_options(index: TagIndex) -> list[dict]:
    """What the scope bar can offer: every frame and box tag that can slice,
    with its values, and for a measured one the range its numbers span."""
    out = []
    for definition in index.tags:
        if not definition.usable or definition.is_person:
            continue
        numeric = definition.raw is not None
        lo = hi = None
        if numeric:
            raw = np.asarray(definition.raw, dtype=np.float64)
            valid = (np.asarray(definition.raw_valid, dtype=bool)
                     if definition.raw_valid is not None else np.isfinite(raw))
            if valid.any():
                lo, hi = float(np.min(raw[valid])), float(np.max(raw[valid]))
            else:
                numeric = False
        out.append({
            "name": definition.name, "label": definition.display, "kind": definition.kind,
            "source": definition.source, "group": definition.group,
            "values": list(definition.values), "numeric": numeric,
            "min": lo, "max": hi, "x_format": definition.x_format, "unit": definition.unit,
            "cuts": definition.cuts,
        })
    out.sort(key=lambda o: (o["name"] in _SCOPE_LAST, o["kind"] != "frame",
                            o["source"] == "auto", o["label"].lower()))
    return out


def apply_scope(table: MatchTable, index: TagIndex, conditions,
                frames_with_match: bool = False) -> tuple[MatchTable, dict]:
    """The section of the eval ``conditions`` describe, and what it kept.

    Frame conditions drop frames, exactly (:func:`subset_table`). Box
    conditions ignore the boxes they rule out (:func:`ignore_boxes`) but keep
    every frame -- the false alarms on a frame belong to no box, so a "small
    boxes only" scope still counts them. ``frames_with_match`` additionally
    drops the frames left with no box in scope, for "frames where a rifle is"
    rather than "rifle boxes, over every frame".
    """
    image_mask, gt_mask = scope_masks(table, index, conditions)
    has_box_condition = any(not index.tag(tag).is_frame for tag, _op, _v in conditions)
    if frames_with_match and has_box_condition:
        with_box = np.zeros(table.num_images, dtype=bool)
        with_box[table.gt_image[gt_mask]] = True
        image_mask &= with_box
    if not image_mask.any():
        raise ScopeError("no frame of this eval is in that scope")
    before = {"images": table.num_images, "gt": table.num_gt,
              "predictions": int(table.pred_score.size)}
    # Boxes first, on the full table, so the gt mask still lines up; then frames.
    table, ignored = ignore_boxes(table, gt_mask)
    if not image_mask.all():
        table = subset_table(table, image_mask)
    after = {"images": table.num_images, "gt": table.num_gt,
             "predictions": int(table.pred_score.size)}
    summary = {
        "conditions": [{"tag": tag, "label": index.tag(tag).display,
                        "kind": index.tag(tag).kind, "op": op, "value": value}
                       for tag, op, value in conditions],
        "frames_with_match": bool(frames_with_match and has_box_condition),
        "before": before, "after": after, "ignored_predictions": ignored,
    }
    return table, summary


def build_auto_tags(table: MatchTable, measures: dict | None = None,
                    box_measures: dict | None = None,
                    class_alias=None,
                    persons=None,
                    image_sources: dict | None = None,
                    local_quality: dict | None = None,
                    dataset_folders: dict | None = None,
                    dataset_name: str = "",
                    ) -> tuple[list[TagDefinition], dict, dict, dict, int, int]:
    """Every tag this eval can be sliced by without anyone having annotated it.

    Returns the definitions, the three mask dictionaries, the count of images
    the measures sidecar could not be attributed to, and the count whose box
    measures were dropped as drifted.
    """
    definitions: list[TagDefinition] = []
    image_masks: dict[tuple[str, str], np.ndarray] = {}
    gt_masks: dict[tuple[str, str], np.ndarray] = {}
    person_masks: dict[tuple[str, str], np.ndarray] = {}

    crowding, masks = _crowding_tag(table)
    definitions.append(crowding)
    image_masks.update(masks)

    source_definitions, masks = _image_source_tags(table, image_sources)
    definitions.extend(source_definitions)
    image_masks.update(masks)

    folder_definitions, masks = _dataset_folder_tag(
        table, image_sources, dataset_folders, dataset_name)
    definitions.extend(folder_definitions)
    image_masks.update(masks)

    frame_w, frame_h = frame_pixels(table, measures)
    if table.has_geometry:
        box_shape, masks = _box_shape_tags(table, frame_w, frame_h)
        gt_masks.update(masks)
    else:
        box_shape = [TagDefinition(
            name=name, label=name.split(":", 1)[1], scope=tag_values.REGION,
            widget="radio", source="auto", missing_label=UNMEASURED,
            status="unavailable", status_detail=NO_GEOMETRY_DETAIL,
        ) for name in BOX_SHAPE_TAGS]
    definitions.extend(box_shape)

    box_drift = 0
    box_definitions: list[TagDefinition] = []
    box_masks: dict = {}
    if box_measures:
        box_definitions, box_masks, box_drift = _box_measure_tags(
            table, box_measures, class_alias, frame_w, frame_h)

    # pose and person size describe a person, so they slice people wherever the
    # data allows it. Where it does not -- an older sidecar that kept no people,
    # or a match table with no prediction boxes to place on them -- they stay
    # box-scope rather than vanishing: the recall-side view they gave before is
    # still true, and an eval does not lose a tag by being old.
    #
    # The source class is not one of those two and does not move with them: it
    # is the dataset's own label for a ground-truth box, not a fact about the
    # person standing on it. It keeps its box scope under either branch, which
    # is also what the composition caution needs -- that caution asks whether a
    # tag's buckets hold the same classes, and the answer cannot depend on
    # whether this eval happened to have people recorded.
    if persons is not None and persons.count:
        person_definitions, masks = _person_measure_tags(persons, frame_w, frame_h)
        definitions.extend(person_definitions)
        person_masks.update(masks)
        superseded = {POSE_TAG, PERSON_SIZE_TAG,
                      *(tag for tag, _key, _label, _unit in POSE_GEOMETRY_TAGS)}
        definitions.extend(
            definition for definition in box_definitions
            if definition.name not in superseded)
        gt_masks.update({key: mask for key, mask in box_masks.items()
                         if key[0] not in superseded})
    elif box_measures:
        definitions.extend(box_definitions)
        gt_masks.update(box_masks)

    # Whichever of the three the data could not produce still gets a row saying
    # so, rather than dropping off the page.
    produced = {definition.name for definition in definitions}
    for name, label in ((POSE_TAG, "pose"), (PERSON_SIZE_TAG, "person size"),
                        (SOURCE_CLASS_TAG, "source class")):
        if name in produced:
            continue
        definitions.append(TagDefinition(
            name=name, label=label, scope=tag_values.REGION, widget="radio",
            source="auto", missing_label=UNMEASURED,
            status="unavailable", status_detail=NO_BOX_MEASURES_DETAIL))
    for name, _key, label, unit in POSE_GEOMETRY_TAGS:
        if name in produced:
            continue
        definitions.append(TagDefinition(
            name=name, label=label, scope=tag_values.REGION, widget="radio",
            source="auto", unit=unit, missing_label=UNMEASURED,
            status="unavailable",
            status_detail=NO_POSE_GEOMETRY_DETAIL if box_measures
            else NO_BOX_MEASURES_DETAIL))

    geometry_definitions, masks = _geometry_tags(table, frame_w, frame_h, persons)
    definitions.extend(geometry_definitions)
    gt_masks.update(masks)

    local_definitions, masks = _local_quality_tags(table, local_quality)
    definitions.extend(local_definitions)
    gt_masks.update(masks)

    ambiguous = 0
    if measures:
        measure_definitions, measure_masks, ambiguous = _image_measure_tags(table, measures)
        definitions.extend(measure_definitions)
        image_masks.update(measure_masks)
    else:
        for name, _key, label, unit in IMAGE_MEASURE_TAGS:
            definitions.append(TagDefinition(
                name=name, label=label, scope=tag_values.FRAME, widget="radio",
                source="auto", unit=unit, missing_label=UNMEASURED,
                status="unavailable", status_detail=NO_MEASURES_DETAIL))
    return definitions, image_masks, gt_masks, person_masks, ambiguous, box_drift


NO_LOCAL_QUALITY_DETAIL = (
    "The neighbourhood of each box has not been measured for this label set. Run "
    "'Measure local quality' -- a CPU pass over the frames, no GPU; it needs this "
    "eval's match table at version 4.")


def _local_quality_tags(table: MatchTable, document: dict | None) -> tuple[list, dict]:
    """Box-scope tags from the local-quality sidecar, or a row per measure saying why not."""
    definitions, masks = [], {}
    if not document or not table.has_gt_boxes:
        why = NO_LOCAL_QUALITY_DETAIL if document is None or table.has_gt_boxes else \
            box_geometry.NO_CORNERS_WHY
        for key, label, unit, detail in local_quality.MEASURES:
            definitions.append(TagDefinition(
                name=local_quality.tag_name(key), label=label, scope=tag_values.REGION,
                widget="radio", source="auto", unit=unit, missing_label=UNMEASURED,
                status="unavailable", status_detail=why, description=detail,
                group="box visibility"))
        return definitions, masks
    joined = local_quality.join(table, document)
    for key, label, unit, detail in local_quality.MEASURES:
        values, valid = joined["columns"][key]
        definition, tag_masks = _measured_tag(
            name=local_quality.tag_name(key), label=label, unit=unit,
            scope=tag_values.REGION, values=values, valid=valid,
            absent=joined["too_small"], absent_label=local_quality.TOO_SMALL)
        definition.description = detail
        definition.group = "box visibility"
        if joined["drifted"]:
            definition.caution = (
                f"{joined['drifted']} box(es) were relabelled since the pass and are "
                "left unmeasured; re-run 'Measure local quality'.")
        definitions.append(definition)
        masks.update(tag_masks)
    return definitions, masks


def _geometry_digest(frame_w, frame_h, persons, person_ids) -> str:
    digest = hashlib.blake2b(digest_size=16)
    for array in (frame_w, frame_h):
        digest.update(np.ascontiguousarray(array, dtype=np.float64).tobytes())
    digest.update(repr(sorted(person_ids)).encode())
    if persons is not None:
        for array in (persons.image, persons.box, persons.gt_person, persons.measured_mask,
                      persons.joints if persons.joints is not None else np.zeros(0)):
            digest.update(np.ascontiguousarray(array).tobytes())
            digest.update(b"|")
    return digest.hexdigest()


def _geometry_tags(table: MatchTable, frame_w: np.ndarray, frame_h: np.ndarray,
                   persons) -> tuple[list[TagDefinition], dict]:
    """Box-scope tags from :mod:`box_geometry`, plus a row per measure it cannot make."""
    person_ids = (set(persons.person_class_ids) if persons is not None
                  else _person_class_ids(table, DEFAULT_PERSON_CLASS_NAMES))
    # Every request re-derives the tag index, and the person and hand measures
    # walk the boxes one by one; the table object is memoized per file, so the
    # result is kept on it, keyed by everything else it was computed from.
    key = ("box_geometry", box_geometry.VERSION, _geometry_digest(frame_w, frame_h, persons, person_ids))
    result = table.cache.get(key)
    if result is None:
        result = box_geometry.measure(table, frame_w, frame_h, persons, person_ids)
        table.cache[key] = result
    definitions: list[TagDefinition] = []
    masks: dict = {}
    for measure in result.measures:
        if measure.kind == "categorical":
            values = list(measure.values)
            choices = list(measure.choices)
            if measure.absent is not None and measure.absent_label:
                for position in np.nonzero(measure.absent & ~measure.valid)[0]:
                    values[position] = measure.absent_label
                if measure.absent_label not in choices and measure.absent_label in values:
                    choices.append(measure.absent_label)
            values = [value if (valid or value == measure.absent_label) else None
                      for value, valid in zip(values, measure.valid)]
            definition, tag_masks = _categorical_tag(
                name=measure.key, label=measure.label, scope=tag_values.REGION,
                values=values, choices=choices, total=table.num_gt)
        else:
            definition, tag_masks = _measured_tag(
                name=measure.key, label=measure.label, unit=measure.unit,
                scope=tag_values.REGION, values=measure.values, valid=measure.valid,
                absent=measure.absent, absent_label=measure.absent_label)
            definition.x_format = measure.x_format
        definition.description = measure.detail
        definition.group = measure.group
        definitions.append(definition)
        masks.update(tag_masks)
    for missing in result.unavailable:
        definitions.append(TagDefinition(
            name=missing.key, label=missing.label, scope=tag_values.REGION, widget="radio",
            source="auto", missing_label=UNMEASURED, status="unavailable",
            status_detail=missing.why, group=missing.group,
            description=next((detail for key, _l, _g, _u, detail in box_geometry.CATALOGUE
                              if key == missing.key), "")))
    return definitions, masks


#: How far one class's share of a tag's buckets may swing before the page says
#: so. A class that is 5% of one bucket and 35% of another is a different
#: population, not a different lighting condition -- and the metric gap between
#: those buckets is then partly, maybe wholly, the class gap. 0.25 is a
#: judgement call about what is worth a sentence, not a significance test: the
#: caution never changes a number, it only stops one being read as something it
#: is not.
COMPOSITION_WARNING_SPREAD = 0.25

#: Buckets smaller than this carry too little to say anything about their
#: composition -- a bucket of four boxes swings to 0% or 100% on one box.
MIN_COMPOSITION_BUCKET = 25


def _composition_caution(table: MatchTable, definition: TagDefinition,
                         masks: dict, class_definition: TagDefinition | None,
                         class_masks: dict) -> str:
    """Warn when a tag's buckets hold different classes, not different conditions.

    The failure this exists for: an eval whose class map collapsed a fine
    taxonomy reports one class, so every slice on the page silently mixes the
    collapsed classes -- and any measure that happens to sort them apart
    inherits their metric gap and presents it as its own. A brightness tercile
    that is 0% rifle in one bucket and 59% in another will show a mAP spread
    that has nothing to do with brightness.

    Found rather than assumed: the shares are right there once the source-class
    tag exists, so the page can say which class moved and by how much instead
    of leaving the reader to notice.
    """
    if class_definition is None or not class_definition.usable:
        return ""
    values = [value for value in definition.values
              if value not in (definition.missing_label, UNMEASURED, NO_PERSON)]
    if len(values) < 2:
        return ""

    # A frame tag selects images; its composition is the classes of the ground
    # truth inside them, which is what the metric it is being read for counts.
    def rows(value):
        mask = masks.get((definition.name, value))
        if mask is None:
            return None
        return mask[table.gt_image] if definition.is_frame else mask

    populations = {value: rows(value) for value in values}
    sizes = {value: int(np.count_nonzero(m)) for value, m in populations.items()
             if m is not None}
    comparable = [value for value, size in sizes.items() if size >= MIN_COMPOSITION_BUCKET]
    if len(comparable) < 2:
        return ""

    worst = None
    for class_value in class_definition.values:
        class_mask = class_masks.get((class_definition.name, class_value))
        if class_mask is None or class_value in (UNMEASURED, class_definition.missing_label):
            continue
        shares = {
            value: float(np.count_nonzero(populations[value] & class_mask)) / sizes[value]
            for value in comparable
        }
        spread = max(shares.values()) - min(shares.values())
        if spread >= COMPOSITION_WARNING_SPREAD and (worst is None or spread > worst[0]):
            worst = (spread, class_value, shares)
    if worst is None:
        return ""

    # The two buckets that actually differ most -- naming the ends of the table
    # would understate a tag whose extremes sit in the middle -- but spelled in
    # the tag's own bucket order, because the reader is about to look at a table
    # in that order and a caution reading "high ... low" sends them back up it.
    _spread, class_value, shares = worst
    extremes = {min(shares, key=shares.get), max(shares, key=shares.get)}
    spelled = " and ".join(f"{shares[value]:.0%} of “{value}”"
                           for value in values if value in extremes)
    return (
        f"These buckets do not hold the same thing: {class_value} is {spelled}. "
        f"A gap between them may be about that, not about {definition.display} — "
        f"cut by “{class_definition.display}” to tell the two apart."
    )


def build_tag_index(
    table: MatchTable,
    document: dict | None = None,
    *,
    declared_specs: list[dict] | None = None,
    measures: dict | None = None,
    box_measures: dict | None = None,
    reasons: dict[str, str] | None = None,
    class_alias=None,
    auto: bool = True,
    persons=None,
    image_sources: dict | None = None,
    local_quality: dict | None = None,
    dataset_folders: dict | None = None,
    dataset_name: str = "",
    frame_codes: dict[str, tuple[np.ndarray, list[str]]] | None = None,
) -> TagIndex:
    """Turn the tag sidecar into masks aligned with the match table's rows.

    ``frame_codes`` gives single-valued frame tags as ``{name: (codes,
    values)}`` -- one code per frame, -1 where unanswered -- instead of a
    sidecar entry per frame; they are held coded (see :class:`MaskTable`).
    A video eval passes its clip, folder and label-source tags this way.

    The join is by image basename (the sidecar keys images the way Label Studio
    named them, the table by the file the loader read) and, for box tags, by
    row — the box's line in its label file. Rows can only be trusted when the
    two files still describe the same boxes, so every box join is checked
    against the class the sidecar recorded beside the row; a disagreement drops
    that image's box tags and is counted, rather than quietly attributing an
    answer to the wrong box.

    ``class_alias`` translates the sidecars' class ids into the eval's space
    before that check — without it the check is comparing two different
    numberings and calls a collapsed class drift. See :class:`ClassAlias`.
    """
    document = document or {}
    reasons = reasons or {}
    frame_w, frame_h = frame_pixels(table, measures)
    declared = {str(spec["name"]): spec for spec in (document.get("tags") or [])}

    # Tags defined on the dataset but absent from the sidecar were the ones that
    # genuinely could not be seen here: the sidecar is written at sync time, so a
    # tag added or renamed since then carries no answers and never became a
    # definition at all. They are listed now, with the reason and the fix.
    unsynced: set[str] = set()
    for spec in (declared_specs or []):
        name = str(spec.get("name") or "")
        if not name:
            continue
        if name in declared:
            # The admin is live truth for the option list; the sidecar only
            # records what the tag looked like at the last sync.
            declared[name] = {**declared[name], **{k: v for k, v in spec.items() if v}}
        else:
            declared[name] = spec
            unsynced.add(name)

    entries = document.get("images") or {}

    definitions: dict[str, TagDefinition] = {
        name: TagDefinition(
            name=name,
            scope=str(spec.get("scope") or tag_values.FRAME),
            widget=str(spec.get("widget") or "radio"),
        )
        for name, spec in declared.items()
    }

    image_index = {name: index for index, name in enumerate(table.images)}
    # Ground-truth rows indexed by (image, row) so a box tag can find its box
    # in one pass rather than scanning per image.
    gt_position = {
        (int(image), int(row)): position
        for position, (image, row) in enumerate(zip(table.gt_image, table.gt_row))
    }

    image_hits: dict[tuple[str, str], list[int]] = {}
    gt_hits: dict[tuple[str, str], list[int]] = {}
    frame_answered: dict[str, set[int]] = {name: set() for name in definitions}
    box_answered: dict[str, set[int]] = {name: set() for name in definitions}

    matched_images = 0
    row_mismatches = 0
    for filename, entry in entries.items():
        index = image_index.get(filename)
        if index is None:
            continue
        matched_images += 1

        for name, raw in (entry.get("frame") or {}).items():
            if name not in definitions:
                continue
            frame_answered[name].add(index)
            for value in value_labels(raw):
                image_hits.setdefault((name, value), []).append(index)

        boxes = entry.get("boxes") or []
        if not boxes:
            continue
        # One disagreement means the sidecar and the labels have drifted apart
        # (relabelled, re-promoted, hand-edited), and every row after it is
        # suspect too — so the whole image's box tags are dropped.
        positions = []
        drifted = False
        for box in boxes:
            position = gt_position.get((index, int(box.get("row", -1))))
            if position is None or not _class_agrees(class_alias, box, table.gt_class[position]):
                drifted = position is not None or drifted
                positions.append(None)
                continue
            positions.append(position)
        if drifted:
            row_mismatches += 1
            continue

        for box, position in zip(boxes, positions):
            if position is None:
                continue
            for name, raw in (box.get("tags") or {}).items():
                if name not in definitions:
                    continue
                box_answered[name].add(position)
                for value in value_labels(raw):
                    gt_hits.setdefault((name, value), []).append(position)

    image_masks = MaskTable()
    gt_masks: dict[tuple[str, str], np.ndarray] = {}
    person_masks: dict[tuple[str, str], np.ndarray] = {}
    frame_codes = frame_codes or {}

    for name, definition in definitions.items():
        if definition.is_frame and name in frame_codes:
            codes, values = frame_codes[name]
            answered = codes >= 0
            definition.total = table.num_images
            definition.answered = int(np.count_nonzero(answered))
            counts = np.bincount(codes[answered], minlength=len(values))
            for value, count in zip(values, counts):
                if count:
                    definition.counts[str(value)] = int(count)
            image_masks.add_coded(name, codes, [str(value) for value in values])
            if 0 < definition.answered < definition.total:
                image_masks[(name, UNANSWERED)] = ~answered
                definition.counts[UNANSWERED] = definition.total - definition.answered
        elif definition.is_frame:
            definition.total = table.num_images
            definition.answered = len(frame_answered[name])
            for (tag_name, value), indices in image_hits.items():
                if tag_name != name:
                    continue
                mask = np.zeros(table.num_images, dtype=bool)
                mask[np.asarray(indices, dtype=np.int64)] = True
                image_masks[(name, value)] = mask
                definition.counts[value] = int(mask.sum())
            if 0 < definition.answered < definition.total:
                mask = np.ones(table.num_images, dtype=bool)
                if frame_answered[name]:
                    mask[np.asarray(sorted(frame_answered[name]), dtype=np.int64)] = False
                image_masks[(name, UNANSWERED)] = mask
                definition.counts[UNANSWERED] = int(mask.sum())
        else:
            definition.total = table.num_gt
            definition.answered = len(box_answered[name])
            for (tag_name, value), indices in gt_hits.items():
                if tag_name != name:
                    continue
                mask = np.zeros(table.num_gt, dtype=bool)
                mask[np.asarray(indices, dtype=np.int64)] = True
                gt_masks[(name, value)] = mask
                definition.counts[value] = int(mask.sum())
            if 0 < definition.answered < definition.total:
                mask = np.ones(table.num_gt, dtype=bool)
                if box_answered[name]:
                    mask[np.asarray(sorted(box_answered[name]), dtype=np.int64)] = False
                gt_masks[(name, UNANSWERED)] = mask
                definition.counts[UNANSWERED] = int(mask.sum())

        if definition.answered == 0:
            # Nothing answered it, so there is no slice to show -- but the tag
            # still gets a row on the page saying so. Rendering one
            # "(unanswered)" table covering the whole dataset would be worse
            # than useless: N tags would each claim a full-width result.
            definition.status = "unsynced" if name in unsynced else "no_answers"
            definition.status_detail = reasons.get(name) or (
                DECLARED_NOT_SYNCED_DETAIL if name in unsynced else NO_ANSWERS_DETAIL
            )
            definition.values = []
            continue

        _order_values(definition, [str(v) for v in (declared[name].get("choices") or [])])

        # Every value the page renders has to be sliceable: resolve_clauses
        # looks a value up by mask and refuses one it cannot find, so a declared
        # option nobody picked would render a row that then 400s when clicked.
        # One shared all-false array -- masks are only ever read, never mutated.
        masks = image_masks if definition.is_frame else gt_masks
        empty = np.zeros(
            table.num_images if definition.is_frame else table.num_gt, dtype=bool)
        for value in definition.values:
            masks.setdefault((name, value), empty)

    ambiguous_filenames = 0
    box_measure_mismatches = 0
    if auto:
        (auto_definitions, auto_image_masks, auto_gt_masks, auto_person_masks,
         ambiguous_filenames, box_measure_mismatches) = build_auto_tags(
            table, measures, box_measures, class_alias, persons, image_sources,
            local_quality, dataset_folders, dataset_name)
        image_masks.update(auto_image_masks)
        gt_masks.update(auto_gt_masks)
        person_masks.update(auto_person_masks)
        for definition in auto_definitions:
            definitions[definition.name] = definition

    # Whether each tag's buckets are comparable to each other at all. Done here
    # rather than per breakdown because it needs the source-class tag, which is
    # only finished once the auto tags above have been merged in.
    class_definition = definitions.get(SOURCE_CLASS_TAG)
    for name, definition in definitions.items():
        if name == SOURCE_CLASS_TAG or not definition.usable:
            continue
        composition = _composition_caution(
            table, definition,
            image_masks if definition.is_frame else gt_masks,
            class_definition, gt_masks)
        definition.caution = " ".join(part for part in (definition.caution, composition) if part)

    # Everything is kept. A tag that cannot slice carries its reason instead of
    # disappearing -- "which tags could I have used here" is the question this
    # page exists to answer, and a silent drop answers it wrong.
    order = {tag_values.FRAME: 0, PERSON_SCOPE: 1, tag_values.REGION: 2}
    source_order = {"annotator": 0, "auto": 1}
    tags = sorted(
        definitions.values(),
        key=lambda d: (order.get(d.scope, 0), source_order.get(d.source, 0), d.name),
    )
    return TagIndex(
        tags=tags,
        image_masks=image_masks,
        gt_masks=gt_masks,
        person_masks=person_masks,
        matched_images=matched_images,
        unmatched_images=len(entries) - matched_images,
        row_mismatches=row_mismatches,
        persons=persons,
        ambiguous_filenames=ambiguous_filenames,
        box_measure_mismatches=box_measure_mismatches,
        frame_w=frame_w, frame_h=frame_h,
    )


# --------------------------------------------------------------------------
# Scoring a slice
# --------------------------------------------------------------------------


def _average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """All-point interpolated AP — the trainer's ``_average_precision``, in numpy.

    Kept line-for-line equivalent (envelope by suffix maximum, area summed over
    the recall steps) rather than approximated with a 101-point COCO sweep: the
    numbers on this page sit next to the eval's own and have to mean the same
    thing.
    """
    if recall.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    steps = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]))


def _true_positives(ious: np.ndarray, gts: np.ndarray, threshold: float) -> np.ndarray:
    """1.0 for each prediction that wins a ground-truth box at ``threshold``.

    A prediction is a true positive when its best same-class box overlaps at or
    above the threshold *and* no higher-scoring prediction already claimed that
    box. Rows are in descending-score order, so the first row mentioning a box
    is its winner — which ``np.unique(..., return_index=True)`` returns,
    because it sorts stably when asked for indices.
    """
    true_positives = np.zeros(ious.size, dtype=np.float64)
    valid = np.nonzero(ious >= threshold)[0]
    if valid.size:
        _, first = np.unique(gts[valid], return_index=True)
        true_positives[valid[first]] = 1.0
    return true_positives


def _curve_stats(scores, ious, gts, gt_count: int, threshold: float, score_cut: float) -> dict:
    """AP over the whole curve, plus precision/recall at the operating cut.

    Read off the true-positive rows alone rather than cumulative sums over
    every prediction: true positives are at most one per ground-truth box, and
    a video eval has millions of predictions behind a few thousand boxes.
    Between two true positives recall is flat and precision only falls, so the
    curve's steps and its precision envelope are all at true-positive rows,
    and the numbers are the same floats the dense curve gives (row ``i`` has
    seen exactly ``i + 1`` predictions, which a float holds exactly).
    """
    if scores.size == 0:
        return {"ap": 0.0, "precision": 0.0, "recall": 0.0}

    valid = np.nonzero(ious >= threshold)[0]
    if valid.size:
        _, first = np.unique(gts[valid], return_index=True)
        tp_rows = np.sort(valid[first])
    else:
        tp_rows = np.zeros(0, dtype=np.int64)
    tp_counts = np.arange(1, tp_rows.size + 1, dtype=np.float64)
    denominator = max(gt_count, 1)

    cut = int(np.count_nonzero(scores >= score_cut))
    if cut == 0:
        precision = recall = 0.0
    else:
        found = float(np.searchsorted(tp_rows, cut))  # true positives in rows < cut
        precision = float(found / float(cut))
        recall = float(found / denominator) if gt_count > 0 else 0.0

    ap = 0.0
    if gt_count > 0:
        recall_at = tp_counts / denominator
        envelope = np.maximum.accumulate(
            (tp_counts / (tp_rows + 1).astype(np.float64))[::-1])[::-1]
        previous = np.concatenate(([0.0], recall_at[:-1]))
        # The trailing step to recall 1.0 at precision 0, kept so the sum runs
        # over the very terms the dense version sums (and rounds the same).
        last = float(recall_at[-1]) if recall_at.size else 0.0
        terms = (recall_at - previous) * envelope
        if last != 1.0:
            terms = np.concatenate((terms, [(1.0 - last) * 0.0]))
        ap = float(np.sum(terms))

    return {"ap": ap, "precision": precision, "recall": recall}


def _f1(precision: float, recall: float) -> float:
    total = precision + recall
    return float(2 * precision * recall / total) if total > 0 else 0.0


def _mean(values) -> float:
    values = [float(value) for value in values]
    return float(sum(values) / len(values)) if values else 0.0


#: The range the match-IoU slider offers. Below 0.05 nearly any overlap is a
#: match; above 0.95 almost none is, and neither end says anything new.
MIN_MATCH_IOU = 0.05
MAX_MATCH_IOU = 0.95

#: Re-scored views kept per table: enough to slide back and forth without
#: refilling each one's caches, few enough that a sweep cannot pin twenty.
_IOU_VIEWS = 4


def at_iou(table: MatchTable, iou: float | None) -> MatchTable:
    """``table`` scored at match IoU ``iou`` instead of the eval's own.

    Nothing is re-run. Every prediction row carries its best same-class IoU and
    which box that was, not a verdict, so "true positive at 0.3" is the same
    greedy, score-ordered match :func:`_true_positives` already does at 0.5 --
    the same thing the partial-detections slider has always swept. Below the
    trainer's lowest threshold it is a what-if the trainer never scored; the
    page says so rather than hiding it.

    The view shares the base table's arrays and its per-threshold claim cache
    (keyed by IoU already) but gets its own ``cache``: the derived arrays
    there -- verdicts, populations, fitted models -- were built at one IoU and
    would answer every other with the wrong one. Views are kept on the base
    table, most recent last, so a request at a recent IoU reuses one.
    """
    if iou is None:
        return table
    iou = round(min(max(float(iou), MIN_MATCH_IOU), MAX_MATCH_IOU), 3)
    base = table
    if abs(iou - base.default_iou) < 1e-9 and base.match_iou is None:
        return base
    views = base.cache.setdefault("iou_views", {})
    view = views.pop(iou, None)
    if view is None:
        view = replace(base, match_iou=iou, cache={})
    views[iou] = view
    while len(views) > _IOU_VIEWS:
        views.pop(next(iter(views)))
    return view


def iou_label(table: MatchTable, prefix: str = "mAP") -> str:
    """``mAP50`` at the eval's own IoU, ``mAP@0.30`` at any other."""
    if abs(table.primary_iou - 0.5) < 1e-9:
        return f"{prefix}50"
    return f"{prefix}@{table.primary_iou:.2f}"


def metrics_for(kind: str, table: MatchTable | None = None) -> list:
    """The metric list a slice of ``kind`` supports, labelled for ``table``'s IoU."""
    metrics = METRICS_BY_KIND[kind][0]
    if table is None or kind != "frame":
        return metrics
    return [(key, iou_label(table) if key == "map50" else label) for key, label in metrics]


def resolve_score_cut(table: MatchTable, score_cut: float | None) -> float:
    """The confidence to score at: the eval's own, or an operator's override.

    Clamped into ``[score_floor, 1]``. The floor is where the stored table stops
    — asking for less is asking about predictions that were never written, and
    answering it would quietly report a slice as emptier than it is.
    """
    if score_cut is None:
        return table.score_threshold
    return float(min(max(float(score_cut), table.score_floor), 1.0))


def image_slice_metrics(table: MatchTable, image_mask: np.ndarray,
                        score_cut: float | None = None) -> dict:
    """The full metric set for a subset of images.

    Mirrors ``metrics.evaluate_detection``: AP integrates the raw NMS-free set
    down to the score floor, while precision/recall/F1 and the counts are read
    at the operating confidence off the deployed (optionally NMS-suppressed)
    set. The mAP means skip classes with no ground truth in the slice, for the
    same reason the trainer's do — averaging a hard zero over a class the slice
    never contains deflates the number without saying anything about the model.

    ``score_cut`` overrides the eval's own operating confidence, which is what
    lets the page sweep a threshold without re-running anything: the table keeps
    every prediction down to ``score_floor``, so any cut at or above that floor
    is a filter over rows already on disk. Below the floor there is no data to
    read, so it clamps rather than inventing an emptier slice than the truth.
    """
    pred_rows = np.flatnonzero(image_mask[table.pred_image])
    op_rows = (np.flatnonzero(image_mask[table.op_image]) if not table.operating_is_ap
               else pred_rows)
    gt_rows = np.flatnonzero(image_mask[table.gt_image])
    return _image_slice_rows(table, pred_rows, op_rows, gt_rows,
                             int(np.count_nonzero(image_mask)), score_cut)


def _image_slice_rows(table: MatchTable, pred_rows: np.ndarray, op_rows: np.ndarray,
                      gt_rows: np.ndarray, images: int,
                      score_cut: float | None = None) -> dict:
    """:func:`image_slice_metrics` over the slice's rows, given directly.

    Rows are ascending, so they keep the table's descending-score order.
    """
    cut = resolve_score_cut(table, score_cut)

    gt_classes = table.gt_class[gt_rows]
    op_scores_all = table.op_score[op_rows]
    op_classes_all = table.op_class[op_rows]
    above = op_scores_all >= cut

    primary = table.primary_iou
    per_class = []
    ap50: list[float] = []
    ap5095: list[float] = []
    for class_id in sorted(table.classes):
        class_gt = int(np.count_nonzero(gt_classes == class_id))

        select = pred_rows[table.pred_class[pred_rows] == class_id]
        scores = table.pred_score[select]
        ious = table.pred_iou[select]
        gts = table.pred_gt[select]

        by_threshold = [
            _curve_stats(scores, ious, gts, class_gt, threshold, cut)
            for threshold in table.iou_thresholds
        ]
        # The match IoU need not be one the trainer scored at: the table keeps
        # each prediction's best same-class IoU, not a verdict, so any
        # threshold is the same greedy match over the same rows.
        at_primary = next(
            (stats for threshold, stats in zip(table.iou_thresholds, by_threshold)
             if abs(threshold - primary) < 1e-9), None)
        if at_primary is None:
            at_primary = _curve_stats(scores, ious, gts, class_gt, primary, cut)

        if table.operating_is_ap:
            operating = at_primary
        else:
            op_select = op_rows[table.op_class[op_rows] == class_id]
            operating = _curve_stats(
                table.op_score[op_select], table.op_iou[op_select], table.op_gt[op_select],
                class_gt, primary, cut,
            )

        class_ap50 = at_primary["ap"]
        class_ap5095 = _mean(entry["ap"] for entry in by_threshold)
        if class_gt > 0:
            ap50.append(class_ap50)
            ap5095.append(class_ap5095)

        per_class.append({
            "class_id": class_id,
            "class_name": table.classes.get(class_id, str(class_id)),
            "ap50": class_ap50,
            "ap50_95": class_ap5095,
            "precision": operating["precision"],
            "recall": operating["recall"],
            "f1": _f1(operating["precision"], operating["recall"]),
            "gt": class_gt,
            "predictions": int(np.count_nonzero(above & (op_classes_all == class_id))),
        })

    # Micro precision/recall: one verdict per prediction across all classes at
    # once, which is what the eval reports as its headline precision/recall.
    gt_total = int(gt_rows.size)
    micro_tp = _true_positives(table.op_iou[op_rows], table.op_gt[op_rows], primary)
    predictions_above = int(np.count_nonzero(above))
    true_above = float(micro_tp[above].sum()) if predictions_above else 0.0
    precision = true_above / predictions_above if predictions_above else 0.0
    recall = true_above / gt_total if gt_total else 0.0

    return {
        "kind": "frame",
        "iou": primary,
        "images": images,
        "gt": gt_total,
        "predictions": predictions_above,
        "map50": _mean(ap50),
        "map50_95": _mean(ap5095),
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "classes_with_gt": len(ap50),
        "per_class": per_class,
    }


def gt_claims(table: MatchTable, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Per ground-truth box: its winning prediction's score and IoU at ``threshold``.

    ``-1`` score means no prediction ever claimed it, at any confidence. Because
    matching runs in descending score order, "found at confidence *s*" is
    exactly "claim score >= *s*" — a cut cannot hand the box to a *different*
    prediction, only take its only claimant away. That is what lets one pass
    answer recall at every operating point.
    """
    key = round(float(threshold), 6)
    cached = table.claims.get(key)
    if cached is not None:
        return cached

    score = np.full(table.num_gt, -1.0)
    iou = np.zeros(table.num_gt)
    valid = np.nonzero(table.op_iou >= threshold)[0]
    if valid.size:
        _, first = np.unique(table.op_gt[valid], return_index=True)
        winners = valid[first]
        score[table.op_gt[winners]] = table.op_score[winners]
        iou[table.op_gt[winners]] = table.op_iou[winners]
    table.claims[key] = (score, iou)
    return score, iou


def gt_slice_metrics(table: MatchTable, gt_mask: np.ndarray,
                     score_cut: float | None = None) -> dict:
    """What a subset of *ground-truth boxes* can honestly be scored on.

    Recall, misses, and how well the boxes that were found were found (IoU,
    confidence). No precision and no AP: a false positive is a prediction, and
    a prediction has no tags, so there is no way to say which slice it belongs
    to. See this module's docstring.

    ``score_cut`` overrides the eval's operating confidence, as in
    :func:`image_slice_metrics` — here it moves which boxes count as found.
    """
    cut = resolve_score_cut(table, score_cut)
    primary = table.primary_iou
    score, iou = gt_claims(table, primary)

    selected = np.nonzero(gt_mask)[0]
    total = int(selected.size)
    found_mask = score[selected] >= cut
    found = int(np.count_nonzero(found_mask))

    per_class = []
    classes = table.gt_class[selected]
    for class_id in sorted(table.classes):
        in_class = classes == class_id
        class_total = int(np.count_nonzero(in_class))
        if not class_total:
            continue
        class_found = int(np.count_nonzero(found_mask & in_class))
        per_class.append({
            "class_id": class_id,
            "class_name": table.classes.get(class_id, str(class_id)),
            "gt": class_total,
            "found": class_found,
            "missed": class_total - class_found,
            "recall": class_found / class_total,
        })

    recall_by_iou = []
    for threshold in table.iou_thresholds:
        threshold_score, _ = gt_claims(table, threshold)
        hits = int(np.count_nonzero(threshold_score[selected] >= cut))
        recall_by_iou.append({"iou": threshold, "recall": hits / total if total else 0.0})

    return {
        "kind": "box",
        "iou": primary,
        "gt": total,
        "found": found,
        "missed": total - found,
        "recall": found / total if total else 0.0,
        "recall_50_95": _mean(entry["recall"] for entry in recall_by_iou),
        "recall_by_iou": recall_by_iou,
        "mean_iou": float(iou[selected][found_mask].mean()) if found else 0.0,
        "mean_score": float(score[selected][found_mask].mean()) if found else 0.0,
        "per_class": per_class,
        "small": total < SMALL_SLICE_BOXES,
    }


# --------------------------------------------------------------------------
# People
# --------------------------------------------------------------------------

#: Slices smaller than this are still computed, but flagged.
SMALL_SLICE_PERSONS = 30

NO_PERSONS_DETAIL = (
    "No people were kept for this label set -- either the box measures have "
    "not been run over it, or they predate per-person rows and recorded only "
    "each box's pose rather than the person behind it. Run 'Measure box "
    "statistics' over this label set."
)
NO_PREDICTION_GEOMETRY_DETAIL = (
    "This eval's match table records no prediction boxes, so a prediction "
    "cannot be attributed to the person it landed on. Run 'Build tag analytics "
    "data' to rewrite it."
)
NO_PEOPLE_FOUND_DETAIL = (
    "The measures pass ran over these frames and found nobody in them."
)

#: Rule defaults, used only when the sidecar does not carry the ones its pass
#: actually ran with. Kept in step with
#: ``friendy_chachkalica/ml/build_measures.py``, which is authoritative.
DEFAULT_CONTAINMENT_MIN = 0.7
DEFAULT_PERSON_IOU_MIN = 0.5
DEFAULT_PERSON_CLASS_NAMES = ("person", "people", "pedestrian")


def _pairwise_intersection(boxes: np.ndarray, others: np.ndarray) -> np.ndarray:
    """``(N, M)`` intersection areas between two sets of xyxy boxes."""
    x0 = np.maximum(boxes[:, None, 0], others[None, :, 0])
    y0 = np.maximum(boxes[:, None, 1], others[None, :, 1])
    x1 = np.minimum(boxes[:, None, 2], others[None, :, 2])
    y1 = np.minimum(boxes[:, None, 3], others[None, :, 3])
    return np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)


def _box_areas(boxes: np.ndarray) -> np.ndarray:
    return (np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
            * np.clip(boxes[:, 3] - boxes[:, 1], 0, None))


def attribute_boxes(boxes: np.ndarray, is_person: np.ndarray, people: np.ndarray,
                    *, containment_min: float, person_iou_min: float) -> np.ndarray:
    """Which person owns each box, as indices into ``people`` (``-1`` for none).

    The rule is ``friendy_chachkalica/ml/build_measures.py::attribute``, applied
    to *predictions* here rather than to ground truth -- vectorized, but the same
    two cases for the same reasons. A box that is itself a person is matched by
    IoU, because the two boxes describe one object and containment would let a
    large foreground figure swallow someone standing behind them; anything else
    is matched by containment, because a helmet's IoU with its own wearer is
    about 0.02 and an argmax over that is noise. Ties go to the smallest
    qualifying person for a contained box and to the best overlap for a person.

    Attributing predictions with the rule the ground truth was attributed by is
    the whole point: score one side by containment and the other by IoU and the
    per-person table would compare two different notions of "on this person".
    """
    if boxes.size == 0 or people.size == 0:
        return np.full(len(boxes), -1, dtype=np.int64)

    intersection = _pairwise_intersection(boxes, people)
    own = _box_areas(boxes)[:, None]
    person_area = _box_areas(people)[None, :]

    contained = intersection / np.maximum(own, 1e-9)
    iou = intersection / np.maximum(own + person_area - intersection, 1e-9)

    person_rows = is_person[:, None]
    score = np.where(person_rows, iou, contained)
    qualifies = score >= np.where(person_rows, person_iou_min, containment_min)
    # A degenerate box has no area to be contained by anything, and dividing by
    # the 1e-9 floor above would hand it a containment of zero or infinity
    # depending on rounding. Excluded outright instead.
    qualifies &= own > 0

    # One argmin over a rank that encodes both tie-breaks: negated overlap for a
    # person box (largest wins), person area for a contained box (smallest wins).
    rank = np.where(person_rows, -score, np.broadcast_to(person_area, score.shape))
    rank = np.where(qualifies, rank, np.inf)
    owner = np.argmin(rank, axis=1).astype(np.int64)
    owner[~qualifies.any(axis=1)] = -1
    return owner


@dataclass
class PersonTable:
    """Everyone the measures pass found, and what belongs to whom.

    The unit here is a person, not a box, which is what makes the questions
    below askable at all: "of the people lying down, how many did the model
    correctly say were unarmed" needs a row for a person carrying nothing, and
    a ground-truth box is not that row -- there is no box.

    ``gt_person`` and ``pred_person`` are the two sides of the same join.
    Ground truth was attributed by the measures pass itself, which numbered the
    boxes with the loader that numbered them for the match table; predictions
    are attributed here, from the match table's own geometry, by the same rule.
    """

    image: np.ndarray            #: (P,) image index per person
    box: np.ndarray              #: (P, 4) normalized xyxy
    pose: list                   #: (P,) posture or None where the engine saw none
    size: np.ndarray             #: (P,) person area as a fraction of the frame
    poses_declared: list         #: postures the pass could emit, in its own order

    gt_person: np.ndarray        #: (num_gt,) owning person, -1 for none
    pred_row: np.ndarray         #: (G,) positions into the table's op_* columns
    pred_person: np.ndarray      #: (G,) owning person per those rows, -1 for none

    #: (num_images,) images the pass actually looked at and whose rows still
    #: line up. Distinguishing these from the rest is what lets "this box sat on
    #: nobody" -- a finding about the frame -- be told apart from "nobody looked
    #: at this frame", which is a finding about the pipeline.
    measured_mask: np.ndarray

    #: Class ids that *are* people, excluded from the per-person questions.
    person_class_ids: frozenset

    #: Images whose sidecar rows no longer line up with the labels, skipped
    #: wholesale rather than attributed to the boxes that now sit on those lines.
    drifted_images: int = 0
    #: Images the sidecar measured, i.e. that could contribute people at all.
    measured_images: int = 0

    #: Sidecar key -> ``((P,) values, (P,) valid)`` for each POSE_GEOMETRY_TAGS
    #: measure the sidecar declares; one it does not declare is absent here.
    geometry: dict = field(default_factory=dict)

    #: Box measures version 4: each person's ``(P, 17, 3)`` joints (x, y as
    #: fractions of the frame, confidence), NaN for a person the posture engine
    #: matched nobody to. ``None`` for a sidecar that kept no joints at all.
    joints: np.ndarray | None = None

    #: ``(side, class_id[, cut]) -> per-person presence``, filled on first use.
    #: The confidence is part of the key on the prediction side only — see
    #: :func:`_presence`.
    presence: dict = field(default_factory=dict)

    @property
    def count(self) -> int:
        return int(self.image.size)


def _person_class_ids(table: MatchTable, names) -> set:
    lowered = {str(name).lower() for name in names}
    return {class_id for class_id, name in table.classes.items()
            if str(name).lower() in lowered}


def build_persons(table: MatchTable, document: dict | None) -> PersonTable | None:
    """Join a box-measure sidecar's people onto a match table, or None.

    None means the question cannot be asked here rather than that the answer is
    empty -- a version 1 sidecar kept no people, and a match table before
    version 3 kept no prediction boxes to place on them. Both are sentences the
    page prints; neither is a zero.
    """
    if not isinstance(document, dict):
        return None
    if table.version < 3:
        # Without prediction boxes every prediction would attribute to nobody,
        # and a per-person table built on that reads as a model that fired at
        # no one -- a confident, wrong answer. Refuse to build it, so the page
        # prints why instead.
        return None
    images = document.get("images") or {}
    if not any(isinstance(entry, dict) and "people" in entry for entry in images.values()):
        return None

    containment_min = float(document.get("containment_min") or DEFAULT_CONTAINMENT_MIN)
    person_iou_min = float(document.get("person_iou_min") or DEFAULT_PERSON_IOU_MIN)
    person_ids = _person_class_ids(
        table, document.get("person_class_names") or DEFAULT_PERSON_CLASS_NAMES)

    image_index = {name: index for index, name in enumerate(table.images)}
    gt_position = {
        (int(image), int(row)): position
        for position, (image, row) in enumerate(zip(table.gt_image, table.gt_row))
    }

    person_image: list[int] = []
    person_box: list[list[float]] = []
    person_pose: list = []
    person_size: list[float] = []
    geometry_keys = _declared_names(document.get("person_measures")) & {
        key for _tag, key, _label, _unit in POSE_GEOMETRY_TAGS}
    person_geometry: dict[str, list] = {key: [] for key in geometry_keys}
    person_joints: list = []
    #: image index -> (first person, count), for attributing predictions below
    per_image: dict[int, tuple[int, int]] = {}

    gt_person = np.full(table.num_gt, -1, dtype=np.int64)
    measured_mask = np.zeros(table.num_images, dtype=bool)
    drifted = 0
    measured = 0

    for filename, entry in images.items():
        index = image_index.get(filename)
        if index is None or not isinstance(entry, dict):
            continue
        measured += 1
        people = entry.get("people") or []

        # Same drift guard as the box-scope join, for the same reason: a relabel
        # moves the rows under the sidecar, and hanging a prediction on the
        # person of the box that now sits on that line is worse than hanging it
        # on nobody. One bad row disqualifies the image, people included --
        # their poses are fine but the boxes attributed to them are not.
        boxes = entry.get("boxes") or []
        positions, bad = [], False
        for box in boxes:
            position = gt_position.get((index, int(box.get("row", -1))))
            if position is None or int(table.gt_class[position]) != int(box.get("class_id", -1)):
                bad = position is not None or bad
                positions.append(None)
                continue
            positions.append(position)
        if bad:
            drifted += 1
            continue
        measured_mask[index] = True

        offset = len(person_image)
        # A box's ``person`` is an index into the sidecar's own list, so a
        # malformed entry may not silently shift the ones after it -- dropping
        # person 3 would hand every later box to the person standing next to
        # its owner. Kept as an explicit map rather than as an offset.
        placed: dict[int, int] = {}
        for source_index, person in enumerate(people):
            corners = person.get("box") or []
            if len(corners) != 4:
                continue
            placed[source_index] = len(person_image)
            person_image.append(index)
            person_box.append([float(value) for value in corners])
            pose = person.get("pose")
            person_pose.append(str(pose) if pose else None)
            ratio = person.get("size ratio")
            person_size.append(float(ratio) if isinstance(ratio, (int, float))
                               and not isinstance(ratio, bool) else 0.0)
            for key, column in person_geometry.items():
                value = person.get(key)
                column.append(float(value) if isinstance(value, (int, float))
                              and not isinstance(value, bool) else np.nan)
            person_joints.append(_joint_array(person.get("joints")))
        per_image[index] = (offset, len(person_image) - offset)

        for box, position in zip(boxes, positions):
            if position is None:
                continue
            owner = box.get("person")
            if isinstance(owner, int) and not isinstance(owner, bool):
                gt_person[position] = placed.get(owner, -1)

    people_boxes = (np.asarray(person_box, dtype=np.float64) if person_box
                    else np.zeros((0, 4), dtype=np.float64))

    pred_row, pred_person = _attribute_predictions(
        table, people_boxes, per_image, person_ids,
        containment_min=containment_min, person_iou_min=person_iou_min)

    declared = []
    for measure in (document.get("person_measures") or []):
        if measure.get("name") == "pose":
            declared = [str(choice) for choice in (measure.get("choices") or [])]
    if not declared:
        declared = sorted({pose for pose in person_pose if pose})

    return PersonTable(
        image=np.asarray(person_image, dtype=np.int64),
        box=people_boxes,
        pose=person_pose,
        size=np.asarray(person_size, dtype=np.float64),
        poses_declared=declared,
        gt_person=gt_person,
        pred_row=pred_row,
        pred_person=pred_person,
        measured_mask=measured_mask,
        geometry={key: _valid_column(column) for key, column in person_geometry.items()},
        person_class_ids=frozenset(person_ids),
        drifted_images=drifted,
        measured_images=measured,
        joints=(np.stack(person_joints) if person_joints else np.zeros((0, 17, 3)))
        if int(document.get("version") or 0) >= 4 else None,
    )


#: Joints per person in the posture engine's (COCO) layout.
JOINT_COUNT = 17


def _joint_array(raw) -> np.ndarray:
    """One person's sidecar joints as ``(17, 3)``, all-NaN when absent or malformed."""
    try:
        joints = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        joints = None
    if joints is None or joints.shape != (JOINT_COUNT, 3):
        return np.full((JOINT_COUNT, 3), np.nan)
    return joints


def _valid_column(column: list) -> tuple[np.ndarray, np.ndarray]:
    """``(values, valid)`` from a list holding NaN where nothing was measured.

    The gaps are zeroed once the mask records them, so nothing downstream that
    sorts or bins the raw values ever meets a NaN.
    """
    values = np.asarray(column, dtype=np.float64)
    valid = ~np.isnan(values)
    return np.where(valid, values, 0.0), valid


def _attribute_predictions(table: MatchTable, people: np.ndarray, per_image: dict,
                           person_ids: set, *, containment_min: float,
                           person_iou_min: float) -> tuple[np.ndarray, np.ndarray]:
    """Each geometry-carrying prediction's owning person, or ``-1``.

    Walks the geometry rows image by image, because attribution only ever looks
    inside one frame -- the same locality that lets the match table be sliced at
    all.
    """
    rows = table.op_geom_row
    owners = np.full(rows.size, -1, dtype=np.int64)
    if not rows.size or not people.size:
        return rows, owners

    image_of_row = table.op_image[rows]
    order = np.argsort(image_of_row, kind="mergesort")
    grouped = image_of_row[order]
    boundaries = np.flatnonzero(np.diff(grouped)) + 1
    for chunk in np.split(order, boundaries):
        if not chunk.size:
            continue
        image = int(image_of_row[chunk[0]])
        offset, count = per_image.get(image, (0, 0))
        if not count:
            continue
        is_person = np.isin(table.op_class[rows[chunk]], list(person_ids)) \
            if person_ids else np.zeros(chunk.size, dtype=bool)
        local = attribute_boxes(
            table.op_geom_box[chunk], is_person, people[offset:offset + count],
            containment_min=containment_min, person_iou_min=person_iou_min)
        owners[chunk] = np.where(local >= 0, local + offset, -1)
    return rows, owners


def _presence(table: MatchTable, persons: PersonTable, class_id: int,
              side: str, cut: float | None = None) -> np.ndarray:
    """Per person: does this class appear on them, in ground truth or in output.

    Memoized on the table: a breakdown asks for the same two arrays once per
    value of a tag, and they are a scan over every box each time. ``cut`` is
    part of the memo key, not just an argument: the confidence slider asks for
    the same class at a dozen confidences in one page load, and a cache keyed
    on the class alone would answer every one of them with the first cut it
    saw. It is ignored on the ``gt`` side, which no confidence can move.
    """
    cut = table.score_threshold if cut is None else float(cut)
    key = (side, int(class_id)) if side == "gt" else (side, int(class_id), cut)
    cached = persons.presence.get(key)
    if cached is not None:
        return cached

    has = np.zeros(persons.count, dtype=bool)
    if side == "gt":
        selected = (persons.gt_person >= 0) & (table.gt_class == class_id)
        has[persons.gt_person[selected]] = True
    else:
        rows = persons.pred_row
        selected = (
            (persons.pred_person >= 0)
            & (table.op_class[rows] == class_id)
            & (table.op_score[rows] >= cut)
        )
        has[persons.pred_person[selected]] = True
    persons.presence[key] = has
    return has


def _rates(hit: int, miss: int, false_alarm: int, correct_reject: int) -> dict:
    """The five rates a 2x2 confusion table supports, plus what defines them.

    ``has_positives``/``has_predictions`` travel with the numbers because a
    recall of 0.0 over nothing and a recall of 0.0 over forty boxes are the
    same float and opposite findings; the page dashes the first.
    """
    actual = hit + miss
    predicted = hit + false_alarm
    negatives = correct_reject + false_alarm
    decisions = hit + miss + false_alarm + correct_reject
    precision = predicted and hit / predicted
    recall = actual and hit / actual
    return {
        "hit": hit, "miss": miss,
        "false_alarm": false_alarm, "correct_reject": correct_reject,
        "gt_yes": actual, "predicted_yes": predicted,
        "precision": float(precision), "recall": float(recall),
        "f1": _f1(float(precision), float(recall)),
        "specificity": float(negatives and correct_reject / negatives),
        "accuracy": float(decisions and (hit + correct_reject) / decisions),
        "has_positives": bool(actual),
        "has_predictions": bool(predicted),
        "has_negatives": bool(negatives),
    }


def scored_class_ids(table: MatchTable, persons: PersonTable) -> list[int]:
    """The classes a per-person question can be asked about.

    Everything but the person classes themselves: "does this person have a
    person on them" is not a question, and including it would put a column of
    near-perfect hits beside the ones a reader is actually reading.
    """
    return [class_id for class_id in sorted(table.classes)
            if class_id not in persons.person_class_ids]


def person_slice_metrics(table: MatchTable, persons: PersonTable,
                         person_mask: np.ndarray,
                         score_cut: float | None = None) -> dict:
    """Score a subset of *people*: did the model get each one's contents right.

    One binary decision per person per class -- "is there a weapon on this
    person", asked of the labels and of the output at the eval's operating
    confidence -- so this is the one view where a false positive has somewhere
    to belong and precision, specificity and accuracy exist. The headline
    numbers are micro-averaged over the classes: every person-class decision
    counts once, which is what makes them comparable across slices that hold
    different mixes of classes.

    ``score_cut`` overrides that operating confidence, as in
    :func:`image_slice_metrics`. It moves only the prediction side of each
    decision: raising it turns false alarms into correct rejections and hits
    into misses, which is exactly the trade the slider exists to show.
    """
    cut = resolve_score_cut(table, score_cut)
    selected = np.nonzero(person_mask)[0]
    total = int(selected.size)

    per_class = []
    hit = miss = false_alarm = correct_reject = 0
    for class_id in scored_class_ids(table, persons):
        gt_has = _presence(table, persons, class_id, "gt")[selected]
        pred_has = _presence(table, persons, class_id, "pred", cut)[selected]
        counts = (
            int(np.count_nonzero(gt_has & pred_has)),
            int(np.count_nonzero(gt_has & ~pred_has)),
            int(np.count_nonzero(~gt_has & pred_has)),
        )
        entry = _rates(*counts, total - sum(counts))
        per_class.append({
            "class_id": class_id,
            "class_name": table.classes.get(class_id, str(class_id)),
            "persons": total, **entry,
        })
        hit, miss, false_alarm = (hit + counts[0], miss + counts[1],
                                  false_alarm + counts[2])
        correct_reject += total - sum(counts)

    images = np.unique(persons.image[selected]).size if total else 0
    return {
        "kind": "person",
        "persons": total,
        "images": int(images),
        "classes_scored": len(per_class),
        "per_class": per_class,
        "small": total < SMALL_SLICE_PERSONS,
        **_rates(hit, miss, false_alarm, correct_reject),
    }


def person_orphans(table: MatchTable, persons: PersonTable) -> dict:
    """Everything the per-person view could not put on a person.

    The per-person table is a closed accounting of people, which means it is
    silently *not* an accounting of boxes: a weapon lying on the ground, or one
    worn by somebody the detector walked past, belongs to no person and appears
    in none of its rows. Dropping those would let a model look good on people
    while missing half the weapons in the dataset, so they are counted here,
    scored on the one thing they support -- was the box found -- and printed
    beside the per-person numbers rather than behind a link.

    Three reasons a box has no person, kept apart because they call for
    different actions: nobody was there (a finding), the frame was never
    measured (run the pass), or its rows drifted (re-sync, then re-run).
    """
    measured = persons.measured_mask

    claim_score, _ = gt_claims(table, table.primary_iou)
    found = claim_score >= table.score_threshold

    on_nobody = (persons.gt_person < 0) & measured[table.gt_image]
    unmeasured = (persons.gt_person < 0) & ~measured[table.gt_image]

    per_class = []
    for class_id in scored_class_ids(table, persons):
        in_class = table.gt_class == class_id
        orphans = int(np.count_nonzero(on_nobody & in_class))
        if not orphans and not int(np.count_nonzero(unmeasured & in_class)):
            continue
        hits = int(np.count_nonzero(on_nobody & in_class & found))
        per_class.append({
            "class_id": class_id,
            "class_name": table.classes.get(class_id, str(class_id)),
            "gt": int(np.count_nonzero(in_class)),
            "on_nobody": orphans,
            "found": hits,
            "missed": orphans - hits,
            "recall": float(orphans and hits / orphans),
            "unmeasured": int(np.count_nonzero(unmeasured & in_class)),
        })

    # Predictions the same three ways. An operating-point row with no geometry
    # at all is its own case: the eval knew the box and the table could not
    # normalize it, which no re-run of the measures pass will fix.
    operating = table.op_score >= table.score_threshold
    scored_classes = set(scored_class_ids(table, persons))
    relevant = operating & np.isin(table.op_class, list(scored_classes)) \
        if scored_classes else np.zeros(table.op_image.size, dtype=bool)
    with_geometry = np.zeros(table.op_image.size, dtype=bool)
    with_geometry[persons.pred_row] = True
    placed = np.zeros(table.op_image.size, dtype=bool)
    placed[persons.pred_row[persons.pred_person >= 0]] = True

    predictions = {
        "total": int(np.count_nonzero(relevant)),
        "on_person": int(np.count_nonzero(relevant & placed)),
        "on_nobody": int(np.count_nonzero(
            relevant & with_geometry & ~placed & measured[table.op_image])),
        "unmeasured": int(np.count_nonzero(
            relevant & with_geometry & ~measured[table.op_image])),
        "no_geometry": int(np.count_nonzero(relevant & ~with_geometry)),
    }

    return {
        "gt_total": table.num_gt,
        "gt_on_person": int(np.count_nonzero(persons.gt_person >= 0)),
        "gt_on_nobody": int(np.count_nonzero(on_nobody)),
        "gt_unmeasured": int(np.count_nonzero(unmeasured)),
        "per_class": per_class,
        "predictions": predictions,
        "people": persons.count,
        "images_measured": persons.measured_images,
        "images_total": table.num_images,
        "images_drifted": persons.drifted_images,
        "images_without_people": int(np.count_nonzero(measured)) - int(
            np.unique(persons.image).size if persons.count else 0),
        "score_threshold": table.score_threshold,
    }


# --------------------------------------------------------------------------
# Filters, cross-tabs, and the report
# --------------------------------------------------------------------------

#: Metrics a slice can be ranked or shaded by, per slice kind. A box-tag slice
#: is deliberately short: see the module docstring on why precision and mAP are
#: not on it.
FRAME_METRICS = [
    ("map50", "mAP50"),
    ("map50_95", "mAP50-95"),
    ("precision", "precision"),
    ("recall", "recall"),
    ("f1", "F1"),
]
BOX_METRICS = [
    ("recall", "recall"),
    ("recall_50_95", "recall (mean over IoU)"),
    ("mean_iou", "mean IoU of found boxes"),
    ("mean_score", "mean confidence of found boxes"),
]
#: A person slice is the one kind where a false positive has an owner, so it is
#: also the only one that can offer specificity and accuracy -- both need the
#: negatives (people carrying nothing), which neither of the other two
#: populations contains a row for.
PERSON_METRICS = [
    ("f1", "F1"),
    ("precision", "precision"),
    ("recall", "recall"),
    ("specificity", "specificity"),
    ("accuracy", "accuracy"),
]

#: Metric set and headline per slice kind, so a caller never has to re-derive
#: "which metrics does this population support".
METRICS_BY_KIND = {
    "frame": (FRAME_METRICS, "map50"),
    "person": (PERSON_METRICS, "f1"),
    "box": (BOX_METRICS, "recall"),
}

#: The denominator each kind counts in, for the column a table puts first.
POPULATION_BY_KIND = {"frame": "images", "person": "persons", "box": "boxes"}

#: Where that denominator lives in a scored slice. Not the same as the label
#: above: a box slice counts ground-truth rows and calls them "boxes".
POPULATION_KEY = {"frame": "images", "person": "persons", "box": "gt"}


def overall_metrics(table: MatchTable, index: TagIndex, kind: str,
                    score_cut: float | None = None) -> dict:
    """The unfiltered slice of one population — what every row is compared to.

    ``score_cut`` has to travel with it: a row scored at the slider's
    confidence and a baseline scored at the eval's would make every delta on
    the page the sum of two different questions.
    """
    if kind == "person":
        persons = index.persons
        return person_slice_metrics(
            table, persons, np.ones(persons.count, dtype=bool), score_cut)
    # The same baseline for every tag of the kind, and every breakdown and
    # scorecard asks for it again: on a video eval of millions of predictions
    # that repeat was half the page. Kept on the table, whose cache a re-scored
    # (``at_iou``) or narrowed copy starts empty.
    key = ("overall", kind, resolve_score_cut(table, score_cut))
    if key not in table.cache:
        if kind == "frame":
            table.cache[key] = image_slice_metrics(
                table, np.ones(table.num_images, dtype=bool), score_cut)
        else:
            table.cache[key] = gt_slice_metrics(
                table, np.ones(table.num_gt, dtype=bool), score_cut)
    return copy.deepcopy(table.cache[key])


class UnknownClause(ValueError):
    """A filter names a tag/value pair this eval's data has no mask for."""


def resolve_clauses(table: MatchTable, index: TagIndex,
                    clauses) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Intersect ``[(tag, value), ...]`` into (image, gt, person masks, kind).

    Clauses are ANDed — that is what a cross-union of tags means here. Mixing a
    frame clause with a box clause is allowed and useful ("occluded boxes, in
    rainy frames"): the frame clause narrows the images, which narrows the
    boxes.

    Which population the result *is* follows from the most specific clause
    present, because that is the one that cannot be expressed in the others:
    person beats box beats frame. A person clause mixed with a box clause
    therefore keeps the people who own at least one box the box clause selected
    — "the people carrying something occluded" — rather than refusing the
    combination, which would leave the cross-tab unable to pair the two.
    """
    persons = index.persons
    person_count = persons.count if persons is not None else 0

    image_mask = np.ones(table.num_images, dtype=bool)
    gt_mask = np.ones(table.num_gt, dtype=bool)
    person_mask = np.ones(person_count, dtype=bool)
    kind = "frame"
    box_clause = False

    for tag, value in clauses:
        key = (str(tag), str(value))
        if key in index.image_masks:
            image_mask = image_mask & index.image_masks[key]
        elif key in index.person_masks:
            person_mask = person_mask & index.person_masks[key]
            kind = "person"
        elif key in index.gt_masks:
            gt_mask = gt_mask & index.gt_masks[key]
            box_clause = True
            if kind != "person":
                kind = "box"
        else:
            raise UnknownClause(f"no people, boxes or images carry {tag} = {value}")

    # A box only counts when its image survives the frame clauses, and a person
    # likewise — both are sub-populations of the images.
    gt_mask = gt_mask & image_mask[table.gt_image]
    if person_count:
        person_mask = person_mask & image_mask[persons.image]
        if box_clause:
            owned = np.zeros(person_count, dtype=bool)
            owners = persons.gt_person[gt_mask & (persons.gt_person >= 0)]
            owned[owners] = True
            person_mask = person_mask & owned
    return image_mask, gt_mask, person_mask, kind


def slice_metrics(table: MatchTable, index: TagIndex, clauses,
                  score_cut: float | None = None) -> dict:
    """Score one filter, on whatever population the clauses resolved to."""
    coded = _coded_frame_slice(table, index, clauses, score_cut)
    if coded is not None:
        return coded
    image_mask, gt_mask, person_mask, kind = resolve_clauses(table, index, clauses)
    if kind == "person":
        result = person_slice_metrics(table, index.persons, person_mask, score_cut)
        result["gt"] = int(np.count_nonzero(gt_mask))
        return result
    if kind == "frame":
        result = image_slice_metrics(table, image_mask, score_cut)
        result["boxes"] = gt_slice_metrics(table, gt_mask, score_cut)
        return result
    result = gt_slice_metrics(table, gt_mask, score_cut)
    result["images"] = int(np.count_nonzero(image_mask))
    return result


def _coded_frame_slice(table: MatchTable, index: TagIndex, clauses,
                       score_cut: float | None) -> dict | None:
    """One value of a coded frame tag, scored off rows grouped once per tag --
    what :func:`slice_metrics` computes for it, without a pass over every
    prediction per value. None when the clauses are anything else.

    A video eval's clip tag has a value per clip over millions of predictions;
    scoring each clip with a full mask made the breakdown a minute long.
    """
    masks = index.image_masks
    clauses = list(clauses)
    if len(clauses) != 1 or not isinstance(masks, MaskTable):
        return None
    tag, value = str(clauses[0][0]), str(clauses[0][1])
    groups = masks.row_groups(tag, value, table)
    if groups is None:
        return None
    pred_rows, op_rows, gt_rows, images = groups
    result = _image_slice_rows(table, pred_rows, op_rows, gt_rows, images, score_cut)
    gt_mask = np.zeros(table.num_gt, dtype=bool)
    gt_mask[gt_rows] = True
    result["boxes"] = gt_slice_metrics(table, gt_mask, score_cut)
    return result


def _row(table: MatchTable, index: TagIndex, definition: TagDefinition, value: str,
         score_cut: float | None = None) -> dict:
    """One value's row in a tag's breakdown table."""
    metrics = slice_metrics(table, index, [(definition.name, value)], score_cut)
    return {"value": value, "count": definition.counts.get(value, 0), **metrics}


def tag_breakdown(table: MatchTable, index: TagIndex, definition: TagDefinition,
                  score_cut: float | None = None) -> dict:
    """Every value of one tag, scored, with the gap against the whole dataset.

    ``score_cut`` scores rows and baseline at a confidence other than the
    eval's own (see :func:`resolve_score_cut`)."""
    kind = definition.kind
    overall = overall_metrics(table, index, kind, score_cut)
    key = METRICS_BY_KIND[kind][1]
    population = POPULATION_BY_KIND[kind]

    rows = [_row(table, index, definition, value, score_cut) for value in definition.values]
    for row in rows:
        # A value nothing falls into has no score, only zeros. Flag it so the
        # page prints dashes: a row reading "mAP50 0.0000" looks like a model
        # that failed, not like a bucket nobody used.
        row["empty"] = row[POPULATION_KEY[kind]] == 0
        # A frame slice holding no ground truth has no mAP and no recall: both
        # are means over an empty set, which comes out 0.0 and reads as a
        # catastrophic score rather than an undefined one. Empty frames are
        # real, and the predictions they attract are worth seeing, so the row
        # stays -- the metrics that need a denominator do not. (The crowding
        # tag makes this bucket guaranteed rather than incidental.)
        row["no_ground_truth"] = (
            definition.is_frame and not row["empty"] and row["gt"] == 0)
        row["delta"] = (
            None if row["empty"] or row["no_ground_truth"]
            else row.get(key, 0.0) - overall.get(key, 0.0))

    return {
        "name": definition.name,
        "label": definition.display,
        "scope": definition.scope,
        "widget": definition.widget,
        "kind": kind,
        "population": population,
        "source": definition.source,
        "unit": definition.unit,
        "description": definition.description,
        "group": definition.group,
        "x_format": definition.x_format,
        "cuts": definition.cuts,
        "status": definition.status,
        "status_detail": definition.status_detail,
        "caution": definition.caution,
        "answered": definition.answered,
        "total": definition.total,
        "truncated": definition.truncated,
        "headline_metric": key,
        "metrics": metrics_for(kind, table),
        "rows": rows,
        "overall": overall,
    }


#: What the scorecard reports per row, by slice kind. Frame rows carry the full
#: set; box rows carry only what a set of ground-truth boxes can answer, so the
#: same column reads as a real number in one row and a dash in the next.
#:
#: ``swept`` says whether the confidence slider moves the column. Average
#: precision integrates the whole precision-recall curve down to the score
#: floor, so a confidence cut cannot change it — the mAP columns sit still
#: while the slider repaints the rest. Saying so in the data keeps the page
#: from looking broken at exactly the moment someone first drags it.
SCORECARD_COLUMNS = [
    ("map50", "mAP50", False),
    ("map50_95", "mAP50-95", False),
    ("precision", "precision", True),
    ("recall", "recall", True),
    ("f1", "F1", True),
]


def scorecard(table: MatchTable, index: TagIndex,
              score_cut: float | None = None) -> dict:
    """Every value of every usable tag, scored, in one table.

    The per-tag breakdowns answer "how does this one tag split the model"; this
    answers "which slice anywhere in the eval is worst", which is the question
    that actually starts an investigation and which no single breakdown can be
    read for.

    Every cell is shaded, and the bounds are per (tag, column): one scale for
    the whole table would rank a box row's recall against a frame row's mAP,
    which do not mean the same thing, and a single scale per tag would flatten
    precision against recall when the slider pulls them in opposite directions.
    Shading a column against itself, within one tag, is the only comparison on
    this page that is honest in both directions.

    Recomputed per ``score_cut`` rather than cached: that is the point of the
    slider, and it costs one pass over masks already built.
    """
    cut = resolve_score_cut(table, score_cut)
    groups = []
    for definition in index.tags:
        if not definition.usable:
            continue
        # Three populations share these columns, and each dashes out the ones
        # it cannot answer (a box row has no precision, a person row no mAP).
        # The alternative — a table per population — would put the worst slice
        # in the eval in whichever of three tables you had not scrolled to,
        # which is the one thing this view exists to prevent.
        kind = definition.kind
        overall = overall_metrics(table, index, kind, cut)
        key = METRICS_BY_KIND[kind][1]

        rows = []
        for value in definition.values:
            metrics = slice_metrics(table, index, [(definition.name, value)], cut)
            population = metrics[POPULATION_KEY[kind]]
            empty = population == 0
            # A frame slice with predictions but no ground truth has no mAP and
            # no recall — both are means over an empty set. It is a real slice
            # worth seeing (it is where false positives live), so the row stays
            # and only the undefined numbers drop out. The crowding tag makes
            # this bucket guaranteed rather than incidental.
            no_gt = kind == "frame" and not empty and metrics["gt"] == 0
            rows.append({
                "value": value,
                "population": int(population),
                "gt": int(metrics["gt"]),
                "empty": bool(empty),
                "no_ground_truth": bool(no_gt),
                "headline": None if (empty or no_gt) else metrics.get(key),
                "delta": (None if (empty or no_gt)
                          else metrics.get(key, 0.0) - overall.get(key, 0.0)),
                "metrics": {
                    name: (None if (empty or no_gt) else metrics.get(name))
                    for name, _label, _swept in SCORECARD_COLUMNS
                },
            })

        # Shading bounds per column, over this tag's rows only. A column whose
        # values are all equal (or has one usable row) spans nothing; it is sent
        # as null so the page leaves those cells unpainted rather than painting
        # an arbitrary extreme across a tag that does not actually vary.
        intensities = {}
        for name, _label, _swept in SCORECARD_COLUMNS:
            seen = [row["metrics"][name] for row in rows
                    if row["metrics"].get(name) is not None]
            low, high = (min(seen), max(seen)) if seen else (None, None)
            span = (high - low) if seen else 0.0
            for row in rows:
                value = row["metrics"].get(name)
                row.setdefault("intensity", {})[name] = (
                    None if value is None or not span else round((value - low) / span, 4)
                )
            intensities[name] = {"low": low, "high": high} if seen else None

        scored = [row["headline"] for row in rows if row["headline"] is not None]
        groups.append({
            "name": definition.name,
            "label": definition.display,
            "kind": kind,
            "source": definition.source,
            "unit": definition.unit,
            "headline_metric": key,
            "population_label": POPULATION_BY_KIND[kind],
            "bounds": intensities,
            "worst": min(scored) if scored else None,
            "best": max(scored) if scored else None,
            "overall": overall.get(key),
            "rows": rows,
        })

    return {
        "score_cut": cut,
        "score_threshold": table.score_threshold,
        "score_floor": table.score_floor,
        "at_eval_threshold": abs(cut - table.score_threshold) < 1e-9,
        "columns": [{"key": key, "label": iou_label(table) if key == "map50" else label,
                     "swept": swept}
                    for key, label, swept in SCORECARD_COLUMNS],
        "groups": groups,
    }


def cross_tab(table: MatchTable, index: TagIndex, tag_a: str, tag_b: str, metric: str,
              score_cut: float | None = None) -> dict:
    """One metric over every combination of two tags' values.

    The intersection, not the union: a cell is images (or boxes) answering both
    ``tag_a = row`` and ``tag_b = column``. Empty combinations are kept as
    blanks rather than dropped, because "no rainy night frames exist" is itself
    worth seeing in the grid.

    ``score_cut`` scores the whole grid at a confidence other than the eval's,
    as everywhere else on this page.
    """
    first = index.tag(tag_a)
    second = index.tag(tag_b)
    if first is None or second is None:
        raise UnknownClause(f"unknown tag in cross-tab: {tag_a} x {tag_b}")

    # The same precedence resolve_clauses applies, worked out once up front so
    # the grid can label its cells before it has scored any of them.
    if first.is_person or second.is_person:
        kind = "person"
    elif first.is_frame and second.is_frame:
        kind = "frame"
    else:
        kind = "box"
    allowed = dict(METRICS_BY_KIND[kind][0])
    if metric not in allowed:
        metric = METRICS_BY_KIND[kind][1]

    rows = []
    values: list[float] = []
    for row_value in first.values:
        cells = []
        for column_value in second.values:
            entry = slice_metrics(
                table, index, [(tag_a, row_value), (tag_b, column_value)], score_cut
            )
            population = entry[POPULATION_KEY[kind]]
            value = entry.get(metric) if population else None
            if value is not None:
                values.append(float(value))
            cells.append({
                "value": value,
                "population": population,
                "gt": entry["gt"],
                "row": row_value,
                "column": column_value,
            })
        rows.append({"label": row_value, "cells": cells})

    low = min(values) if values else 0.0
    high = max(values) if values else 1.0
    span = (high - low) or 1.0
    for row in rows:
        for cell in row["cells"]:
            cell["intensity"] = (
                None if cell["value"] is None else round((cell["value"] - low) / span, 4)
            )

    return {
        "tag_a": tag_a,
        "tag_b": tag_b,
        "metric": metric,
        "metric_label": allowed[metric],
        "kind": kind,
        "columns": second.values,
        "rows": rows,
        "metrics": metrics_for(kind, table),
        "population_label": POPULATION_BY_KIND[kind],
    }


def comparable_tags(columns) -> list[dict]:
    """Every tag at least one of the compared evals can be sliced by.

    The union, not the intersection: compared evals may be on different datasets
    (the compare page has always allowed that), and a tag only one of them
    carries is still worth looking at — the others simply say so.
    """
    seen: dict[str, dict] = {}
    for column in columns:
        for definition in column["index"].tags:
            if not definition.usable or definition.name in seen:
                continue
            seen[definition.name] = {
                "name": definition.name, "label": definition.display,
                "kind": definition.kind,
                "source": definition.source,
            }
    return list(seen.values())


def _comparability_warnings(columns) -> list[str]:
    """Ways these evals are not really comparable, per slice.

    The overall table can get away without these; a per-slice number cannot. A
    gap on one bucket is small enough to be explained by a threshold difference,
    and a reader who is not told will explain it with the model instead.
    """
    warnings = []
    datasets = {column.get("dataset") for column in columns if column.get("dataset")}
    if len(datasets) > 1:
        warnings.append(
            "These evals are on different datasets (" + ", ".join(sorted(datasets))
            + "), so a measured tag's buckets were cut over different populations "
              "and 'high' does not mean the same thing in each column.")
    thresholds = {column["table"].score_threshold for column in columns}
    if len(thresholds) > 1:
        warnings.append(
            "They were scored at different operating confidences ("
            + ", ".join(f"{value:g}" for value in sorted(thresholds))
            + "), so a precision or recall gap may be the threshold rather than the model.")
    ious = {tuple(column["table"].iou_thresholds) for column in columns}
    if len(ious) > 1:
        warnings.append("They used different IoU thresholds, so mAP50-95 is not "
                        "comparable between these columns.")
    return warnings


def compare_tag(columns, tag: str, metric: str) -> dict:
    """One metric over one tag's values, with a column per compared eval.

    ``columns`` is ``[{"label", "dataset", "table", "index"}, ...]``. A column
    whose eval does not carry the tag renders as an explicit gap rather than
    being dropped, so a four-way comparison never silently becomes a two-way one.
    """
    present = [c for c in columns
               if c["index"].tag(tag) is not None and c["index"].tag(tag).usable]
    if not present:
        raise UnknownClause(f"none of the compared evals can be sliced by {tag}")

    first = present[0]["index"].tag(tag)
    # The first column that carries the tag decides which population it is, and
    # so which metrics the grid may offer. Compared evals can disagree -- one
    # old enough to have no people still has a box-scope pose tag -- so a column
    # whose kind differs is scored on its own terms and flagged, rather than
    # being read off a metric it does not have.
    allowed = dict(METRICS_BY_KIND[first.kind][0])
    if metric not in allowed:
        metric = METRICS_BY_KIND[first.kind][1]

    # The first column that has the tag sets the row order; anything only a
    # later column carries follows, so the grid reads like its breakdown table.
    values: list[str] = []
    for column in present:
        for value in column["index"].tag(tag).values:
            if value not in values:
                values.append(value)

    rows = []
    for value in values:
        cells = []
        for column in columns:
            definition = column["index"].tag(tag)
            if definition is None or not definition.usable or value not in definition.values:
                cells.append({"value": None, "population": None, "absent": True})
                continue
            entry = slice_metrics(column["table"], column["index"], [(tag, value)])
            population = entry[POPULATION_KEY[entry["kind"]]]
            mismatched = entry["kind"] != first.kind
            cells.append({
                "value": None if mismatched or not population else entry.get(metric),
                "population": population, "absent": False,
                "mismatched_kind": mismatched, "kind": entry["kind"],
            })
        numbers = [c["value"] for c in cells if c["value"] is not None]
        best = max(numbers) if len(numbers) > 1 and len(set(numbers)) > 1 else None
        for cell in cells:
            cell["is_best"] = best is not None and cell["value"] == best
        rows.append({"value": value, "cells": cells})

    return {
        "tag": tag, "label": first.display, "metric": metric,
        "metric_label": allowed[metric],
        "kind": first.kind,
        "population_label": POPULATION_BY_KIND[first.kind],
        "columns": [{
            "label": column["label"],
            "absent": column["index"].tag(tag) is None
                      or not column["index"].tag(tag).usable,
        } for column in columns],
        "rows": rows,
        "metrics": METRICS_BY_KIND[first.kind][0],
        "warnings": _comparability_warnings(columns) + (
            ["One of these evals scores this tag over a different population "
             "(people vs ground-truth boxes), so its column is left blank "
             "rather than compared against a number that means something else."]
            if any(cell.get("mismatched_kind")
                   for row in rows for cell in row["cells"]) else []),
    }


def _reproduction_check(computed: dict, stored: dict | None) -> dict | None:
    """Compare the unfiltered slice against the eval's own stored metrics.

    This page re-implements the trainer's accumulation, so it owes the reader
    proof that it agrees with it. With no filter applied the two are computing
    the same thing over the same rows and must land on the same number; a gap
    means this module is wrong, not the eval, and the page says so instead of
    quietly presenting slices built on a broken aggregation.
    """
    if not isinstance(stored, dict):
        return None
    checks = []
    worst = 0.0
    for key, label in (("map50", "mAP50"), ("map50_95", "mAP50-95"),
                       ("precision", "precision"), ("recall", "recall")):
        expected = stored.get(key)
        if not isinstance(expected, (int, float)):
            continue
        actual = float(computed.get(key, 0.0))
        difference = abs(actual - float(expected))
        worst = max(worst, difference)
        checks.append({"label": label, "stored": float(expected),
                       "computed": actual, "difference": difference})
    if not checks:
        return None
    return {"checks": checks, "worst": worst, "agrees": worst <= 1e-4}


# --------------------------------------------------------------------------
# Test sets: one model, several datasets
# --------------------------------------------------------------------------
#
# An eval queued against several test datasets at once is several ordinary
# evals sharing a ``test_group`` (see ``training.services.test_sets``), so each
# set keeps its own page, hard images and comparison. What none of them can
# show on its own is the spread between sets, and the number for all of them
# together -- which is the same one-property argument as every slice on this
# page, run the other way: matching is per image, so appending one set's rows
# to another's changes no verdict, and the concatenation scores exactly as one
# eval over the union would have.


def pool_tables(tables: list[MatchTable]) -> tuple[MatchTable | None, str]:
    """Concatenate several evals' match tables into one, or say why not.

    Only for the frame metrics: the pooled table carries no prediction
    geometry, so it has no people, and no tag index, so it has no slices. Its
    image names are prefixed with the set's position, because two test sets can
    both hold a ``000001.jpg``.

    Refuses rather than approximates when the tables do not describe the same
    scoring -- a different class space would add one set's class 3 to another
    set's class 3, and a different operating confidence would make the pooled
    precision a blend of two questions.
    """
    if not tables:
        return None, "no test set has a match table yet"
    first = tables[0]
    for other in tables[1:]:
        if other.classes != first.classes:
            return None, ("the sets were scored in different class spaces, so their "
                          "classes cannot be added together")
        if list(other.iou_thresholds) != list(first.iou_thresholds):
            return None, "the sets were scored at different IoU thresholds"
        if other.score_threshold != first.score_threshold:
            return None, ("the sets were scored at different operating confidences "
                          f"({first.score_threshold:g} vs {other.score_threshold:g})")

    images, gt_parts, pred_parts, op_parts = [], [], [], []
    frame_parts = []
    image_offset = gt_offset = 0
    for position, table in enumerate(tables):
        images.extend(f"{position}/{name}" for name in table.images)
        if table.frame_w.size:
            frame_parts.append((table.frame_w, table.frame_h))
        else:
            unknown = np.full(table.num_images, -1.0)
            frame_parts.append((unknown, unknown))
        gt_parts.append((table.gt_image + image_offset, table.gt_class, table.gt_row,
                         table.gt_w, table.gt_h))
        for parts, columns in (
            (pred_parts, (table.pred_image, table.pred_class, table.pred_score,
                          table.pred_iou, table.pred_gt)),
            (op_parts, (table.op_image, table.op_class, table.op_score,
                        table.op_iou, table.op_gt)),
        ):
            image, klass, score, iou, gt = columns
            # -1 is "matched nothing" and has to stay that, not become a real row.
            parts.append((image + image_offset, klass, score, iou,
                          np.where(gt >= 0, gt + gt_offset, gt)))
        image_offset += table.num_images
        gt_offset += table.num_gt

    def _joined(parts):
        columns = [np.concatenate(column) for column in zip(*parts)]
        # Each part is already in descending-score order; a stable sort over
        # the concatenation keeps ties in set order, which is the order a
        # single eval over the sets laid end to end would have met them in.
        order = _stable_score_order(columns[2])
        return [column[order] for column in columns]

    pred_image, pred_class, pred_score, pred_iou, pred_gt = _joined(pred_parts)
    operating_is_ap = all(table.operating_is_ap for table in tables)
    if operating_is_ap:
        op_image, op_class, op_score, op_iou, op_gt = (
            pred_image, pred_class, pred_score, pred_iou, pred_gt)
    else:
        op_image, op_class, op_score, op_iou, op_gt = _joined(op_parts)
    gt_image, gt_class, gt_row, gt_w, gt_h = (np.concatenate(column)
                                              for column in zip(*gt_parts))

    return MatchTable(
        path=first.path,
        version=min(table.version for table in tables),
        iou_thresholds=list(first.iou_thresholds),
        score_threshold=first.score_threshold,
        # The pooled table only holds every set's rows above the highest floor.
        score_floor=max(table.score_floor for table in tables),
        backfilled=any(table.backfilled for table in tables),
        classes=dict(first.classes),
        images=images,
        gt_image=gt_image, gt_class=gt_class, gt_row=gt_row, gt_w=gt_w, gt_h=gt_h,
        pred_image=pred_image, pred_class=pred_class, pred_score=pred_score,
        pred_iou=pred_iou, pred_gt=pred_gt,
        op_image=op_image, op_class=op_class, op_score=op_score,
        op_iou=op_iou, op_gt=op_gt,
        operating_is_ap=operating_is_ap,
        op_geom_row=np.zeros(0, dtype=np.int64),
        op_geom_box=np.zeros((0, 4), dtype=np.float64),
        geom_cut=0.0,
        frame_w=np.concatenate([w for w, _h in frame_parts]),
        frame_h=np.concatenate([h for _w, h in frame_parts]),
    ), ""


#: The per-set table's columns, in the order the page prints them.
TEST_SET_METRICS = [
    ("map50", "mAP50"),
    ("map50_95", "mAP50-95"),
    ("precision", "precision"),
    ("recall", "recall"),
    ("f1", "F1"),
]


def _whole(table: MatchTable) -> dict:
    return image_slice_metrics(table, np.ones(table.num_images, dtype=bool))


def test_set_breakdown(entries: list[dict]) -> dict:
    """Every test set's headline metrics side by side, plus all of them pooled.

    ``entries`` is one dict per set: ``label`` (the dataset), ``table`` (its
    :class:`MatchTable`, or None while it is still running or never wrote one)
    and ``problem`` (why there is no table). Everything else on an entry --
    links, status, which one is the current page -- rides through untouched.

    Every set's row is scored from its table by the same function the pooled row
    is, not read off the eval's stored metrics, so the rows and the pool add up
    by construction; each eval's own page already checks that function against
    the trainer's numbers.

    Two summaries, because they answer different questions: **pooled** is the
    model over every image of every set (a set twice the size counts twice),
    **mean of sets** weighs each set once (a small, hard set is not drowned out).
    A gap between them is itself worth reading.
    """
    rows, scored = [], []
    for entry in entries:
        table = entry.get("table")
        row = {key: value for key, value in entry.items() if key != "table"}
        if table is None:
            row["metrics"] = None
        else:
            row["metrics"] = _whole(table)
            scored.append((row, table))
        rows.append(row)

    # Best/worst per metric across the sets, marked rather than colour-ramped:
    # with two to five rows a ramp says nothing a marker doesn't.
    for key, _label in TEST_SET_METRICS:
        values = [row["metrics"][key] for row, _table in scored
                  if not (key.startswith("map") and not row["metrics"]["gt"])]
        if len(values) < 2 or len(set(values)) < 2:
            continue
        for row, _table in scored:
            value = row["metrics"][key]
            row.setdefault("best", {})[key] = value == max(values)
            row.setdefault("worst", {})[key] = value == min(values)

    pooled, pooled_problem = None, ""
    if len(scored) >= 2:
        table, pooled_problem = pool_tables([table for _row, table in scored])
        if table is not None:
            pooled = _whole(table)
    elif len(entries) >= 2:
        pooled_problem = "fewer than two sets have results yet"
    if pooled is not None and len(scored) < len(entries):
        pooled_problem = (f"only {len(scored)} of {len(entries)} sets have results, so "
                          "this pools those alone")

    mean = None
    if len(scored) >= 2:
        # Sets with no ground truth have an undefined mAP rather than a zero one
        # (see image_slice_metrics), so they sit the mAP means out.
        mean = {}
        for key, _label in TEST_SET_METRICS:
            values = [row["metrics"][key] for row, _table in scored
                      if not (key.startswith("map") and not row["metrics"]["gt"])]
            mean[key] = _mean(values) if values else None
        for key in ("images", "gt", "predictions"):
            mean[key] = sum(row["metrics"][key] for row, _table in scored)

    # Per class: AP50 and recall per set, keyed by class *name* so a set whose
    # table numbers classes differently still lines up (pool_tables refuses those;
    # this grid does not have to).
    names: list[str] = []
    for row, _table in scored:
        for entry in row["metrics"]["per_class"]:
            if entry["class_name"] not in names:
                names.append(entry["class_name"])
    per_class = []
    for name in names:
        cells = []
        for row, _table in scored:
            match = next((c for c in row["metrics"]["per_class"]
                          if c["class_name"] == name), None)
            cells.append(None if match is None else {
                "ap50": match["ap50"] if match["gt"] else None,
                "recall": match["recall"] if match["gt"] else None,
                "gt": match["gt"],
            })
        pooled_cell = None
        if pooled is not None:
            match = next((c for c in pooled["per_class"] if c["class_name"] == name), None)
            if match is not None:
                pooled_cell = {"ap50": match["ap50"] if match["gt"] else None,
                               "recall": match["recall"] if match["gt"] else None,
                               "gt": match["gt"]}
        per_class.append({"class_name": name, "cells": cells, "pooled": pooled_cell})

    # Flattened to one list of cells per row so the template walks columns
    # instead of looking keys up in a dict, which Django templates cannot do.
    def _cells(metrics, marked=None):
        cells = []
        for key, _label in TEST_SET_METRICS:
            undefined = key.startswith("map") and metrics.get("gt") == 0
            cells.append({
                "value": None if undefined else metrics.get(key),
                "undefined": undefined,
                "best": bool(marked and marked.get("best", {}).get(key)),
                "worst": bool(marked and marked.get("worst", {}).get(key)),
            })
        return cells

    for row in rows:
        if row["metrics"] is not None:
            row["cells"] = _cells(row["metrics"], row)

    return {
        "rows": rows,
        "scored": len(scored),
        "pooled_cells": _cells(pooled) if pooled is not None else None,
        "mean_cells": _cells(mean) if mean is not None else None,
        "pooled": pooled,
        "pooled_problem": pooled_problem,
        "mean": mean,
        "per_class": per_class,
        "per_class_columns": [row["label"] for row, _table in scored],
        "metrics": TEST_SET_METRICS,
    }


#: How each population is named where a heading has to name it.
KIND_LABELS = {
    "frame": "Frame tags",
    "person": "Person tags",
    "box": "Box tags",
}


def all_tags_table(breakdowns: list[dict]) -> list[dict]:
    """Every value of every tag on one grid, split by the population it scores.

    One table per population rather than one table overall, because the three
    do not share a metric set and never can: a frame slice has mAP, a person
    slice has specificity, a box slice has neither. Forcing them into one grid
    would mean a column that is blank for two thirds of its rows, which reads
    as missing data rather than as an undefined quantity.

    Shading is normalized **within each tag**, per column: the question a reader
    brings here is "which of this tag's values does the model struggle on",
    and scaling across tags would answer a different one -- the darkest cell
    would just be whichever tag happens to contain the dataset's hardest slice,
    every time.
    """
    groups = []
    for kind, label in KIND_LABELS.items():
        # A breakdown carries its list already labelled for the IoU it was scored at.
        metrics = next((b["metrics"] for b in breakdowns if b["kind"] == kind),
                       METRICS_BY_KIND[kind][0])
        entries = []
        for breakdown in breakdowns:
            if breakdown["kind"] != kind:
                continue
            rows = []
            for row in breakdown["rows"]:
                undefined = row["empty"] or row.get("no_ground_truth")
                rows.append({
                    "value": row["value"],
                    "population": row[POPULATION_KEY[kind]],
                    "empty": row["empty"],
                    "delta": row["delta"],
                    "cells": [{"key": key, "share": None,
                               "value": None if undefined else row.get(key)}
                              for key, _label in metrics],
                })
            for position in range(len(metrics)):
                numbers = [entry["cells"][position]["value"] for entry in rows
                           if entry["cells"][position]["value"] is not None]
                # One number is not a spread, and a row of identically shaded
                # cells would imply a comparison that was never made.
                if len(numbers) < 2 or min(numbers) == max(numbers):
                    continue
                low, span = min(numbers), max(numbers) - min(numbers)
                for entry in rows:
                    cell = entry["cells"][position]
                    if cell["value"] is not None:
                        cell["share"] = round((cell["value"] - low) / span, 4)
            entries.append({
                "name": breakdown["name"], "label": breakdown["label"],
                "source": breakdown["source"], "unit": breakdown["unit"],
                "rows": rows,
                "overall": [{"key": key, "value": breakdown["overall"].get(key)}
                            for key, _label in metrics],
            })
        if entries:
            groups.append({
                "kind": kind, "label": label, "metrics": metrics,
                "population_label": POPULATION_BY_KIND[kind], "tags": entries,
            })
    return groups


def person_section(table: MatchTable, index: TagIndex) -> dict:
    """The per-person view, or the reason this eval cannot have one.

    Everything keyed to people lives here rather than beside the box tables:
    the numbers answer a different question over a different population, and
    the one thing guaranteed to mislead is a precision from this section read
    next to a recall from that one as though they shared a denominator.
    """
    persons = index.persons
    if persons is None:
        return {"available": False, "detail": (
            NO_PREDICTION_GEOMETRY_DETAIL if table.version < 3 else NO_PERSONS_DETAIL)}
    if not persons.count:
        return {"available": False, "detail": NO_PEOPLE_FOUND_DETAIL}

    return {
        "available": True,
        "detail": "",
        "persons": persons.count,
        "overall": overall_metrics(table, index, "person"),
        "orphans": person_orphans(table, persons),
        "classes": [table.classes.get(class_id, str(class_id))
                    for class_id in scored_class_ids(table, persons)],
        "metrics": PERSON_METRICS,
    }


def report(table: MatchTable, index: TagIndex, stored_metrics: dict | None = None,
           score_cut: float | None = None) -> dict:
    """Everything the tag analytics page renders on first load.

    ``score_cut`` scores every count-based number at a confidence other than
    the eval's own; ``None`` is the eval's operating point."""
    at_eval_cut = score_cut is None
    score_cut = resolve_score_cut(table, score_cut)
    if abs(score_cut - table.score_threshold) < 1e-9:
        at_eval_cut = True
    cut = None if at_eval_cut else score_cut
    overall_frame = overall_metrics(table, index, "frame", cut)
    overall_box = overall_metrics(table, index, "box", cut)

    # Only tags that can actually slice get a table. The rest are listed with
    # the reason they cannot, which is the half of the picture this page used
    # to leave out entirely.
    usable = [d for d in index.tags if d.usable]
    breakdowns = [tag_breakdown(table, index, definition, cut) for definition in usable]
    frame_tags = [d.name for d in usable if d.is_frame]
    box_tags = [d.name for d in usable if d.kind == "box"]
    person_tags = [d.name for d in usable if d.is_person]
    tags_without_data = [
        {
            "name": d.name, "label": d.display, "kind": d.kind,
            "source": d.source, "status": d.status, "detail": d.status_detail,
            "description": d.description, "group": d.group,
        }
        for d in index.tags if not d.usable
    ]

    return {
        "overall": overall_frame,
        "overall_boxes": overall_box,
        "breakdowns": [b for b in breakdowns if b["kind"] != "person"],
        "person_breakdowns": [b for b in breakdowns if b["kind"] == "person"],
        "all_tags": all_tags_table(breakdowns),
        "persons": person_section(table, index),
        "tags_without_data": tags_without_data,
        "frame_tags": frame_tags,
        "box_tags": box_tags,
        "person_tags": person_tags,
        "tags": [
            {
                "name": d.name, "label": d.display, "kind": d.kind,
                "source": d.source, "usable": d.usable,
                "values": d.values, "counts": d.counts,
                "answered": d.answered, "total": d.total,
            }
            for d in usable
        ],
        "tag_sources": {
            "annotator": sum(1 for d in index.tags if d.source == "annotator"),
            "computed": sum(1 for d in index.tags if d.source == "auto"),
            "without_data": len(tags_without_data),
        },
        "coverage": {
            "images": table.num_images,
            "gt": table.num_gt,
            "images_with_tags": index.matched_images,
            "images_not_in_eval": index.unmatched_images,
            "row_mismatches": index.row_mismatches,
            "box_measure_mismatches": index.box_measure_mismatches,
            "ambiguous_filenames": index.ambiguous_filenames,
            "match_table_version": table.version,
        },
        "score_threshold": table.score_threshold,
        "score_floor": table.score_floor,
        "score_cut": score_cut,
        "at_eval_cut": at_eval_cut,
        "iou_thresholds": table.iou_thresholds,
        "match_iou": table.primary_iou,
        "default_iou": table.default_iou,
        "at_default_iou": table.at_default_iou,
        # Below the trainer's lowest threshold it never matched like this.
        "iou_what_if": table.primary_iou < min(table.iou_thresholds) - 1e-9,
        "ap_label": iou_label(table),
        "operating_is_ap": table.operating_is_ap,
        "backfilled": table.backfilled,
        "frame_metrics": metrics_for("frame", table),
        "box_metrics": BOX_METRICS,
        "person_metrics": PERSON_METRICS,
        # The stored metrics were scored at the eval's IoU; at another there is
        # nothing to reproduce.
        "check": _reproduction_check(overall_frame, stored_metrics)
        if table.at_default_iou and at_eval_cut else None,
    }


#: Names the drivers page shows that are not tags.
_EXTRA_GLOSSARY = {
    "class": "The class of the box (or of the prediction, under false alarms).",
    "predicted box size": "How big each kept prediction is -- the false-alarm stand-in for "
                          "box size, since a false alarm has no ground-truth box.",
}


def tag_glossary(index: TagIndex) -> dict[str, str]:
    """``{name shown on the page: what it is}`` for every tag, for hover text.

    Keyed by the display name (what the reader actually points at) and by the
    tag's own name. A computed tag says what it measures; an annotator's tag
    which population it labels and the answers it allows.
    """
    details = {spec["name"]: spec.get("detail", "") for spec in AUTO_TAG_CATALOGUE}
    glossary = dict(_EXTRA_GLOSSARY)
    for definition in index.tags:
        text = definition.description or details.get(definition.name, "")
        if not text and definition.source != "auto":
            where = {"frame": "each frame", "box": "each box",
                     "person": "each person"}[definition.kind]
            answers = [str(value) for value in definition.values][:8]
            text = f"An annotator's tag, answered for {where}"
            if answers:
                text += ": " + ", ".join(answers) + ("…" if len(definition.values) > 8 else "")
            text += "."
        if definition.unit and text and definition.unit not in text:
            text += f" Unit: {definition.unit}."
        if text:
            glossary[definition.display] = text
            glossary[definition.name] = text
    return glossary
