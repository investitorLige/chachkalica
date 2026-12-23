"""Per-architecture builder-option specs — the config UI's mirror of the adapters.

The trainer (``friendy_chachkalica``) is model-specific only inside its ``adapters/``:
every ``build_<arch>(num_classes, **params)`` signature defines the knobs that
architecture accepts. This module re-declares those knobs so the admin can offer
a real form field per option (a size dropdown, thresholds, backbone weights …)
instead of hand-typed JSON, while the DB stays model-agnostic — every value here
is still stored in :attr:`ExperimentModel.params` and spread back into the model
YAML entry by :mod:`training.services.config_gen`.

Keep this in sync with ``friendy_chachkalica/ml/adapters/*.py``:
one entry per selectable ``build_<arch>`` kwarg. ``key`` is the ``params`` key
(and the YAML kwarg name); ``kind`` picks the widget; ``default`` is the adapter
default shown as guidance (a blank field means "use the adapter default").
"""

import json
import os

# Each RF-DETR variant runs at a native square resolution, and its DINOv2 backbone
# requires the input side divisible by ``patch_size * num_windows``. Both are mirrored
# from the rfdetr package's per-variant ModelConfig so the admin form can pre-fill the
# resolution field on variant selection and validate a hand-typed override against the
# right multiple (56 for base's patch-14/4 backbone, 32 for the patch-16/2 variants).
RFDETR_VARIANT_RESOLUTION: dict[str, dict[str, int]] = {
    "nano":   {"native": 384, "multiple": 32},
    "small":  {"native": 512, "multiple": 32},
    "medium": {"native": 576, "multiple": 32},
    "base":   {"native": 560, "multiple": 56},
    "large":  {"native": 704, "multiple": 32},
}

# variant -> native resolution, handed to the form JS so selecting a variant fills
# the resolution field with its native value.
RFDETR_NATIVE_RESOLUTIONS = {
    variant: spec["native"] for variant, spec in RFDETR_VARIANT_RESOLUTION.items()
}

# Each spec: {key, label, kind, choices?, default?, help?}
#   kind in {"choice", "int", "float", "bool", "str"}
#   choices: list of "value" or ("value", "label")
ARCH_FIELD_SPECS: dict[str, list[dict]] = {
    "retinanet": [
        {
            "key": "variant", "label": "Size / variant", "kind": "choice",
            "choices": ["resnet50_fpn", "resnet50_fpn_v2"],
            "default": "resnet50_fpn_v2",
            "help": "RetinaNet backbone/FPN variant. Resize isn't exposed here — "
                    "torchvision's internal default always applies (800 shorter "
                    "side, capped at 1333 longer side, aspect-preserving, not "
                    "square). After resizing, torchvision zero-pads each side up "
                    "to a multiple of 32 so a batch can stack; that canvas is "
                    "rectangular and depends on whatever's in the batch, not a "
                    "fixed size — unlike rtdetr/rfdetr/yolox's fixed square canvas.",
        },
        {
            "key": "weights_backbone", "label": "Backbone weights", "kind": "str",
            "help": "ImageNet backbone weights, e.g. DEFAULT. Ignored when "
                    "'pretrained' loads the full COCO weights.",
        },
        {
            "key": "trainable_backbone_layers", "label": "Trainable backbone layers",
            "kind": "int",
            "help": "How many backbone stages to fine-tune (0–5). Blank = torchvision default.",
        },
    ],
    "rfdetr": [
        {
            "key": "variant", "label": "Size / variant", "kind": "choice",
            "choices": ["nano", "small", "medium", "base", "large"],
            "default": "base",
            "help": "RF-DETR size (all Apache-2.0). xlarge/2xlarge are non-free and rejected. "
                    "Selecting a variant fills the resolution below with its native value.",
            "attrs": {"data-native-resolutions": json.dumps(RFDETR_NATIVE_RESOLUTIONS)},
        },
        {
            "key": "resolution", "label": "Input resolution", "kind": "int",
            "help": "Square input size, pre-filled with the selected variant's native "
                    "resolution. Must stay divisible by the variant's patch stride (56 for "
                    "base, 32 for nano/small/medium/large) or it crashes on epoch 1. "
                    "Every input is resized (up or down, aspect-preserving) so its longest "
                    "side hits this, then zero-padded (bottom-right) onto the square canvas "
                    "— never stretched. Blank = the variant's native resolution.",
        },
        {
            "key": "score_threshold", "label": "Score threshold", "kind": "float",
            "default": 0.5,
            "help": "Default confidence cutoff used at prediction time.",
        },
        {
            "key": "nms_threshold", "label": "val_metrics_nms_iou_threshold", "kind": "float",
            "help": "IoU for deduplicating this model's boxes in val/test "
                    "precision/recall/F1 only — inference stays NMS-free and mAP is "
                    "unaffected. Blank = the experiment's operating NMS threshold.",
        },
        {
            "key": "freeze_backbone", "label": "Freeze backbone", "kind": "bool",
            "default": False,
            "help": "Freeze the DINOv2 encoder; the multi-scale projector on top of it "
                    "keeps training.",
        },
    ],
    "rtdetr": [
        # RT-DETR's backbone size *is* its pretrained checkpoint, so the size
        # selector lives in the unified "Pretrained weights" dropdown below
        # (see WEIGHTS_CATALOG["rtdetr"]) rather than as a separate variant kwarg.
        {
            "key": "score_threshold", "label": "Score threshold", "kind": "float",
            "default": 0.5, "help": "Default confidence cutoff used at prediction time.",
        },
        {
            "key": "nms_threshold", "label": "val_metrics_nms_iou_threshold", "kind": "float",
            "help": "IoU for deduplicating this model's boxes in val/test "
                    "precision/recall/F1 only — inference stays NMS-free and mAP is "
                    "unaffected. Blank = the experiment's operating NMS threshold.",
        },
        {
            "key": "input_max_size", "label": "Input max size", "kind": "int",
            "default": 640, "help": "Working resolution: every input is resized "
                    "(up OR down) so its longest side hits this, then padded to a "
                    "square. Higher = more accurate and more memory. For person-crop "
                    "pipelines keep it at the model's native size (640 for rtdetr) — "
                    "lowering it to 'match' small crops upscales them less and "
                    "reduces accuracy.",
        },
        {
            "key": "input_size_multiple", "label": "Input size multiple", "kind": "int",
            "default": 32, "help": "Pad each side up to this multiple.",
        },
        {
            "key": "ignore_mismatched_sizes", "label": "Ignore mismatched sizes",
            "kind": "bool", "default": True,
            "help": "Re-init the head when the pretrained class count differs.",
        },
        {
            "key": "trainable_backbone_layers", "label": "Trainable backbone layers",
            "kind": "int",
            "help": "How many backbone stages to fine-tune (0–5). Blank = fully trainable.",
        },
    ],
    "dfine": [
        # D-FINE's backbone/decoder size *is* its pretrained checkpoint too (each
        # ustc-community/dfine-{nano,small,medium,large,xlarge}-* repo id carries
        # its own backbone_config), so — like rtdetr — the size selector lives in
        # the "Pretrained weights" dropdown (WEIGHTS_CATALOG["dfine"]) rather than
        # a separate variant kwarg. Its geometry (stretch to a square canvas, no
        # padding) is also rtdetr's exactly, confirmed against transformers'
        # modeling_d_fine.py.
        {
            "key": "score_threshold", "label": "Score threshold", "kind": "float",
            "default": 0.5, "help": "Default confidence cutoff used at prediction time.",
        },
        {
            "key": "nms_threshold", "label": "val_metrics_nms_iou_threshold", "kind": "float",
            "help": "IoU for deduplicating this model's boxes in val/test "
                    "precision/recall/F1 only — inference stays NMS-free and mAP is "
                    "unaffected. Blank = the experiment's operating NMS threshold.",
        },
        {
            "key": "input_max_size", "label": "Input max size", "kind": "int",
            "default": 640, "help": "Working resolution: every input is resized "
                    "(up OR down) so its longest side hits this, then padded to a "
                    "square. Higher = more accurate and more memory. For person-crop "
                    "pipelines keep it at the model's native size (640 for dfine) — "
                    "lowering it to 'match' small crops upscales them less and "
                    "reduces accuracy.",
        },
        {
            "key": "input_size_multiple", "label": "Input size multiple", "kind": "int",
            "default": 32, "help": "Pad each side up to this multiple.",
        },
        {
            "key": "ignore_mismatched_sizes", "label": "Ignore mismatched sizes",
            "kind": "bool", "default": True,
            "help": "Re-init the head when the pretrained class count differs.",
        },
        {
            "key": "trainable_backbone_layers", "label": "Trainable backbone layers",
            "kind": "int",
            "help": "How many backbone stages to fine-tune (0–5). Blank = fully trainable.",
        },
    ],
    "fasterrcnn": [
        # Order follows the forward pass: input resize -> backbone -> RPN
        # (proposal filtering in the same order torchvision applies it:
        # pre-NMS top-N -> score filter -> NMS -> post-NMS top-N) -> RoI head/output.
        {
            "key": "min_size", "label": "Resize min side", "kind": "int",
            "help": "Shorter-side resize target before the backbone. Blank = torchvision "
                    "default (800).",
        },
        {
            "key": "max_size", "label": "Resize max side", "kind": "int",
            "help": "Longer-side resize cap. Blank = torchvision default (1333). "
                    "Aspect ratio is preserved (not square); after resizing, "
                    "torchvision zero-pads each side up to a multiple of 32 so a "
                    "batch can stack — that canvas is rectangular and depends on "
                    "whatever's in the batch, not a fixed size.",
        },
        {
            "key": "variant", "label": "Size / variant", "kind": "choice",
            "choices": [
                "resnet50_fpn", "resnet50_fpn_v2",
                "mobilenet_v3_large_fpn", "mobilenet_v3_large_320_fpn",
            ],
            "default": "resnet50_fpn_v2",
            "help": "Faster R-CNN backbone/FPN variant. resnet50_fpn_v2 has the best "
                    "accuracy; the mobilenet_v3 variants trade accuracy for speed. "
                    "torchvision's COCO-pretrained weights for every variant are "
                    "BSD-3-Clause (safe for commercial use) — tick 'pretrained' to load them.",
        },
        {
            "key": "weights_backbone", "label": "Backbone weights", "kind": "str",
            "help": "ImageNet backbone weights, e.g. DEFAULT. Ignored when "
                    "'pretrained' loads the full COCO weights.",
        },
        {
            "key": "trainable_backbone_layers", "label": "Trainable backbone layers",
            "kind": "int",
            "help": "How many backbone stages to fine-tune (0–5). Blank = torchvision default.",
        },
        {
            "key": "rpn_pre_nms_top_n_test", "label": "RPN pre-NMS top-N (eval)", "kind": "int",
            "help": "Proposals kept per FPN level before RPN NMS, at inference time. "
                    "Blank = torchvision default (1000).",
        },
        {
            "key": "rpn_score_thresh", "label": "RPN score threshold", "kind": "float",
            "help": "Objectness floor for dropping proposals early. Blank = torchvision "
                    "default (0.0).",
        },
        {
            "key": "rpn_nms_thresh", "label": "rpn_nms_iou_threshold", "kind": "float",
            "help": "IoU threshold for suppressing overlapping proposals. Blank = "
                    "torchvision default (0.7).",
        },
        {
            "key": "rpn_post_nms_top_n_test", "label": "RPN post-NMS top-N (eval)", "kind": "int",
            "help": "Proposals kept after RPN NMS, at inference time — this is how many "
                    "get fed to the RoI heads (the main proposal-count/speed knob). "
                    "Blank = torchvision default (1000).",
        },
        {
            "key": "box_score_thresh", "label": "Box score threshold", "kind": "float",
            "help": "Final-detection confidence floor applied by the RoI head. "
                    "Blank = torchvision default (0.05).",
        },
        {
            "key": "box_nms_thresh", "label": "box_nms_iou_threshold", "kind": "float",
            "help": "IoU threshold for the final class-aware NMS. Blank = torchvision "
                    "default (0.5).",
        },
        {
            "key": "box_detections_per_img", "label": "Detections per image", "kind": "int",
            "help": "Max final detections kept per image. Blank = torchvision default (100).",
        },
    ],
    "ecdet": [
        # ECDet's geometry is RT-DETR's exactly (stretch to a square canvas, no
        # padding), so these mirror the rtdetr specs above — but its size IS a
        # variant kwarg, unlike RT-DETR whose size is its checkpoint.
        {
            "key": "variant", "label": "Size / variant", "kind": "choice",
            "choices": [
                ("ecdet-s", "ecdet-s — 51.7 COCO AP, 10M params (fastest)"),
                ("ecdet-m", "ecdet-m — 54.3 COCO AP, 18M params"),
                ("ecdet-l", "ecdet-l — 57.0 COCO AP, 31M params"),
                ("ecdet-x", "ecdet-x — 57.9 COCO AP, 49M params (most accurate)"),
            ],
            "default": "ecdet-l",
            "help": "ECDet size (all Apache-2.0). The variant picks the distilled "
                    "ECViT backbone plus the encoder/decoder widths. Every variant "
                    "is trained at a square 640 — unlike RF-DETR there is no "
                    "per-variant native resolution to match.",
        },
        {
            "key": "score_threshold", "label": "Score threshold", "kind": "float",
            "default": 0.5, "help": "Default confidence cutoff used at prediction time.",
        },
        {
            "key": "nms_threshold", "label": "val_metrics_nms_iou_threshold", "kind": "float",
            "help": "IoU for deduplicating this model's boxes in val/test "
                    "precision/recall/F1 only — inference stays NMS-free and mAP is "
                    "unaffected. Blank = the experiment's operating NMS threshold.",
        },
        {
            "key": "input_max_size", "label": "Input max size", "kind": "int",
            "default": 640, "help": "Working resolution: every input is resized "
                    "(up OR down) to exactly this square, aspect ratio NOT "
                    "preserved and no padding — that is upstream ECDet's own "
                    "preprocessing. Keep it at the native 640 unless you have a "
                    "reason; upstream also supports 1280 for high-resolution "
                    "training. Changing it changes the model: the decoder builds "
                    "its anchors from this size, so a warm start must keep it.",
        },
        {
            "key": "input_size_multiple", "label": "Input size multiple", "kind": "int",
            "default": 32, "help": "Round the canvas up to this multiple. The ECViT "
                    "patch embed is stride-16 and the encoder consumes strides "
                    "8/16/32, so 32 is the floor.",
        },
        {
            "key": "trainable_backbone_layers", "label": "Trainable backbone layers",
            "kind": "int",
            "help": "How many of 5 backbone groups to fine-tune (0 freezes the whole "
                    "ECViT, 5 leaves it fully trainable). Blank = fully trainable.",
        },
    ],
    "yolox": [
        {
            "key": "variant", "label": "Size / variant", "kind": "choice",
            "choices": ["yolox-nano", "yolox-tiny", "yolox-s", "yolox-m", "yolox-l", "yolox-x"],
            "default": "yolox-s",
            "help": "YOLOX size (all Apache-2.0).",
        },
        {
            "key": "score_threshold", "label": "Score threshold", "kind": "float",
            "default": 0.3, "help": "Default confidence cutoff used at prediction time.",
        },
        {
            "key": "nms_threshold", "label": "nms_iou_threshold", "kind": "float",
            "default": 0.45, "help": "IoU threshold for non-maximum suppression.",
        },
        {
            "key": "input_max_size", "label": "Input max size", "kind": "int",
            "default": 640, "help": "Working resolution: every input is resized "
                    "(up OR down) so its longest side hits this, then letterboxed "
                    "onto a square canvas — padded with YOLOX's native gray value "
                    "(114), not zero. Higher = more accurate and more memory. "
                    "Native test/train size is 416 for nano/tiny, 640 for "
                    "s/m/l/x — for TRT export keep this at the variant's native "
                    "size (see the pretrained-weights dropdown above for which).",
        },
        {
            "key": "input_size_multiple", "label": "Input size multiple", "kind": "int",
            "default": 32, "help": "Pad each side up to this multiple. YOLOX's FPN "
                    "downsamples by 32, so the canvas must stay a multiple of it.",
        },
        {
            "key": "trainable_backbone_layers", "label": "Trainable backbone layers",
            "kind": "int",
            "help": "How many backbone stages to fine-tune (0–5). Blank = fully trainable.",
        },
    ],
}

# rtdetr_gun is the rtdetr adapter with different defaults (the converted gun
# checkpoint, /255-only input normalization), so it takes rtdetr's options.
ARCH_FIELD_SPECS["rtdetr_gun"] = ARCH_FIELD_SPECS["rtdetr"]

# Every params key any arch's form owns. On save we strip these from params
# before re-applying the selected arch's values, so switching arch never leaves
# a stale kwarg (e.g. yolox's nms_threshold) that a different adapter would reject.
ALL_SPEC_KEYS = {spec["key"] for specs in ARCH_FIELD_SPECS.values() for spec in specs}

FIELD_PREFIX = "xm_"  # form-field namespace: xm_<arch>_<key>


def field_name(arch: str, key: str) -> str:
    """Form-field name for an (arch, param-key) spec — unique across archs."""
    return f"{FIELD_PREFIX}{arch}_{key}"


def spec_field_names() -> list[str]:
    """Every builder-option form-field name, in arch/spec declaration order.

    Shared by the form (which declares the fields) and the admin inline (which
    lays them out) so the two never drift.
    """
    return [
        field_name(arch, spec["key"])
        for arch, specs in ARCH_FIELD_SPECS.items()
        for spec in specs
    ]


def normalized_choices(spec: dict) -> list[tuple[str, str]]:
    """Spec choices as (value, label) pairs (a bare string becomes (s, s))."""
    out = []
    for choice in spec.get("choices", []):
        if isinstance(choice, (list, tuple)):
            out.append((str(choice[0]), str(choice[1])))
        else:
            out.append((str(choice), str(choice)))
    return out


# ---------------------------------------------------------------------------
# Pretrained-weights selection (the ``weights`` params key)
# ---------------------------------------------------------------------------
# Unlike the builder options above, weights is ONE dropdown per model row whose
# options are (a) partly dynamic — the operator's own trained models are added
# by the form — and (b) variant-aware: an option can belong to a single variant.
# config_gen still only reads ``params["weights"]``; the form resolves the
# dropdown selection into that key (see ExperimentModelForm). See the
# ``pretrained-weights-catalog`` note for how these were verified.

WEIGHTS_KEY = "weights"
WEIGHTS_FIELD_PREFIX = "xm_weights_"  # form field name: xm_weights_<arch>

# Sentinel option values, resolved by ExperimentModelForm.save():
WEIGHTS_NONE = ""                # train from scratch (random init)
WEIGHTS_DEFAULT = "__default__"  # the arch/variant's published default (weights=True)
WEIGHTS_CUSTOM = "__custom__"    # use the free-text custom path/URL field
WEIGHTS_FRIENDY_PREFIX = "__friendy__:"
INIT_CHECKPOINT_KEY = "init_checkpoint"


def friendy_weights_value(checkpoint_path: str) -> str:
    """Encode a promoted Friendy checkpoint as a dropdown value."""
    return f"{WEIGHTS_FRIENDY_PREFIX}{checkpoint_path}"


def friendy_checkpoint_from_value(value: str) -> str | None:
    if isinstance(value, str) and value.startswith(WEIGHTS_FRIENDY_PREFIX):
        return value[len(WEIGHTS_FRIENDY_PREFIX):]
    return None


# Every arch already exposes a "freeze the backbone" builder option as one of its
# ARCH_FIELD_SPECS above — a 0-5 trainable_backbone_layers count (torchvision-style;
# 0 freezes everything) for every arch except RF-DETR, whose adapter instead takes a
# plain freeze_backbone bool. The "Fine-tune model…" action offers this as a single
# checkbox rather than making the operator pick the right per-arch knob; this
# resolves that checkbox into the params patch the selected arch actually needs.
def freeze_params(arch: str, freeze: bool) -> dict:
    """The builder kwarg(s) implementing a "freeze backbone" checkbox for ``arch``.

    Empty when unchecked — leaving the key unset gives every adapter's own
    fully-trainable default, same as an ordinary (non-fine-tune) run.
    """
    if not freeze:
        return {}
    if arch == "rfdetr":
        return {"freeze_backbone": True}
    return {"trainable_backbone_layers": 0}


# Archs whose published default is variant-resolved by the adapter when it gets
# ``weights=True`` (torchvision COCO enum / YOLOX per-variant URL / RF-DETR
# per-variant default / ECDet per-variant release asset). RT-DETR and D-FINE are
# excluded: their size *is* their checkpoint, so they list explicit repo ids
# instead of a single "default".
WEIGHTS_DEFAULT_ARCHS = {"retinanet", "fasterrcnn", "yolox", "rfdetr", "ecdet"}

# torchvision accepts weight-enum names, not arbitrary checkpoint paths/URLs.
# Its published defaults already have dedicated options. ECDet is excluded by
# choice, not by capability — ``build_ecdet`` does accept an arbitrary URL/path,
# but the three curated tiers (COCO / distilled backbone / scratch) cover every
# intended use and a free-text field here would mostly invite mismatched
# checkpoints. Add "ecdet" here if that changes. D-FINE is included alongside
# rtdetr/rfdetr: it takes an arbitrary HF repo id or local path too, and its own
# catalog is already richer (9 entries) than a curated-tiers case like ecdet's.
WEIGHTS_CUSTOM_ARCHS = {"yolox", "rtdetr", "rtdetr_gun", "rfdetr", "dfine"}

# Published, appropriately-licensed checkpoints offered per arch *beyond* the
# variant default. Each entry: {value, label, variant?}. ``value`` is written
# verbatim into params["weights"] (a URL, HF repo id, rfdetr registry filename,
# or local path). ``variant`` (optional) ties the option to a single variant of
# that arch — the form tags the <option> with data-variant so the JS shows it
# only while that variant is selected; omit it for options valid everywhere.
WEIGHTS_CATALOG: dict[str, list[dict]] = {
    "retinanet": [],   # torchvision exposes only one COCO enum per variant
    "fasterrcnn": [],  # (same) — default/none/custom is the whole story
    "yolox": [],       # ByteTrack person/crowd weights added once re-hosted locally
    "rfdetr": [
        {
            # Objects365-pretrained base backbone (matches base's dinov2 encoder).
            # Broader pretrain than COCO — often a better start for domain shift.
            "value": "rf-detr-base-o365.pth",
            "label": "Objects365 (base) — broader pretrain",
            "variant": "base",
            "train_res": "560",  # base's native square resolution
        },
    ],
    "ecdet": [
        {
            # The middle tier, and upstream's own default recipe (`train.py` with
            # no `-t`): load the per-variant distilled ECViT backbone and leave the
            # encoder/decoder fresh. `build_ecdet` reads this sentinel and resolves
            # which ecvit*.pth the selected variant needs, so it is not tagged to
            # one variant. No `train_res` — a backbone carries no detection
            # resolution to match.
            "value": "backbone",
            "label": "Distilled ECViT backbone only (no detector head)",
        },
    ],
    "rtdetr": [
        # Size == checkpoint for RT-DETR, so these double as the size selector.
        # RT-DETRv2 beats v1 at every size (largest gain on r18/r34); all Apache-2.0.
        # Every RT-DETR(v1/v2) COCO checkpoint is trained at a square 640.
        {"value": "PekingU/rtdetr_r18vd", "label": "r18vd — v1 (smallest)", "train_res": "640"},
        {"value": "PekingU/rtdetr_r34vd", "label": "r34vd — v1", "train_res": "640"},
        {"value": "PekingU/rtdetr_r50vd", "label": "r50vd — v1 (original default)", "train_res": "640"},
        {"value": "PekingU/rtdetr_r101vd", "label": "r101vd — v1 (largest)", "train_res": "640"},
        {"value": "PekingU/rtdetr_v2_r18vd", "label": "r18vd — v2 (+1.6 AP over v1)", "train_res": "640"},
        {"value": "PekingU/rtdetr_v2_r34vd", "label": "r34vd — v2 (+1.0 AP over v1)", "train_res": "640"},
        {"value": "PekingU/rtdetr_v2_r50vd", "label": "r50vd — v2", "train_res": "640"},
        {"value": "PekingU/rtdetr_v2_r101vd", "label": "r101vd — v2", "train_res": "640"},
    ],
    "rtdetr_gun": [
        # The CLEI 2024 handgun detector (labt1/GunDetection-RTDETR, model "R18B":
        # RT-DETR r18vd, 1 class "gun", trained on ~7k CCTV frames), converted
        # from its ONNX export. The repo has no license — internal use only.
        {"value": "/app/models/rtdetr_gun_B", "label": "R18B gun detector (CLEI 2024, CCTV)", "train_res": "640"},
        # Same topology without the gun training, for an A/B against R18B.
        {"value": "PekingU/rtdetr_r18vd", "label": "r18vd — v1 COCO (no gun pretraining)", "train_res": "640"},
    ],
    "dfine": [
        # Size == checkpoint for D-FINE too (see ARCH_FIELD_SPECS["dfine"]).
        # obj2coco (Objects365-pretrained, then COCO-finetuned) beats the
        # plain-coco tier by 2-3 AP at every size upstream ships it for (no
        # nano-obj2coco exists upstream). All ustc-community/Apache-2.0, all
        # trained at a square 640.
        {"value": "ustc-community/dfine-nano-coco", "label": "nano — 42.8 COCO AP, 4M params (fastest)", "train_res": "640"},
        {"value": "ustc-community/dfine-small-coco", "label": "small — 48.5 COCO AP, 10M params", "train_res": "640"},
        {"value": "ustc-community/dfine-medium-coco", "label": "medium — 52.3 COCO AP, 19M params (original default)", "train_res": "640"},
        {"value": "ustc-community/dfine-large-coco", "label": "large — 54.0 COCO AP, 31M params", "train_res": "640"},
        {"value": "ustc-community/dfine-xlarge-coco", "label": "xlarge — 55.8 COCO AP, 62M params (most accurate)", "train_res": "640"},
        {"value": "ustc-community/dfine-small-obj2coco", "label": "small — 50.7 AP, Objects365+COCO", "train_res": "640"},
        {"value": "ustc-community/dfine-medium-obj2coco", "label": "medium — 55.1 AP, Objects365+COCO", "train_res": "640"},
        # NB the real repo id carries an ``-e25`` suffix (upstream ships this one
        # tier as an epoch-25 checkpoint); the plain ``dfine-large-obj2coco`` name
        # does not resolve. Caught when populating the offline HF cache.
        {"value": "ustc-community/dfine-large-obj2coco-e25", "label": "large — 57.3 AP, Objects365+COCO", "train_res": "640"},
        {"value": "ustc-community/dfine-xlarge-obj2coco", "label": "xlarge — 59.3 AP, Objects365+COCO", "train_res": "640"},
    ],
}

# Input resolution each arch's variant-resolved "COCO pretrained (default)" option
# was trained at, surfaced next to the weights dropdown so an operator can choose a
# matching training resolution. It is *guidance, not a constraint* — detectors
# fine-tune fine off-resolution — so the UI only annotates the option and never
# auto-sets the training resolution.
#
# A dict value is a {variant: res} map the form/JS resolves against the row's
# selected variant (the default's resolution genuinely depends on the variant); a
# bare string is a single value used for every variant. RT-DETR and D-FINE are
# absent: neither has a "default" option (their size IS their checkpoint — see
# WEIGHTS_CATALOG above; each catalog entry carries its own "train_res" instead).
_TORCHVISION_MULTISCALE = "800 shorter side (≤1333)"
WEIGHTS_DEFAULT_TRAIN_RES: dict[str, object] = {
    # YOLOX test/train size: 416 for nano/tiny, 640 for s/m/l/x.
    "yolox": {
        "yolox-nano": "416", "yolox-tiny": "416",
        "yolox-s": "640", "yolox-m": "640", "yolox-l": "640", "yolox-x": "640",
    },
    # RF-DETR's default is each variant's native square resolution.
    "rfdetr": {variant: str(res) for variant, res in RFDETR_NATIVE_RESOLUTIONS.items()},
    # Every ECDet variant's COCO checkpoint is trained at a square 640.
    "ecdet": "640",
    # torchvision COCO recipes: 800 shorter-side multi-scale, except the dedicated
    # low-res mobilenet_v3_large_320 variant (320 shorter side, ≤640).
    "retinanet": _TORCHVISION_MULTISCALE,
    "fasterrcnn": {
        "resnet50_fpn": _TORCHVISION_MULTISCALE,
        "resnet50_fpn_v2": _TORCHVISION_MULTISCALE,
        "mobilenet_v3_large_fpn": _TORCHVISION_MULTISCALE,
        "mobilenet_v3_large_320_fpn": "320 shorter side (≤640)",
    },
}


def weights_field_name(arch: str) -> str:
    """Form-field name for an arch's pretrained-weights dropdown."""
    return f"{WEIGHTS_FIELD_PREFIX}{arch}"


def weights_field_names() -> list[str]:
    """Every weights dropdown field name, in arch declaration order."""
    return [weights_field_name(arch) for arch in ARCH_FIELD_SPECS]


def weights_base_choices(arch: str) -> list[tuple[str, str]]:
    """Static (value, label) options for an arch's weights dropdown.

    The form appends the operator's own trained models (dynamic) on top of these.
    """
    out: list[tuple[str, str]] = [
        (WEIGHTS_NONE, "None — train from scratch (random init)")
    ]
    if arch in WEIGHTS_DEFAULT_ARCHS:
        out.append((WEIGHTS_DEFAULT, "COCO pretrained (default)"))
    for entry in WEIGHTS_CATALOG.get(arch, []):
        out.append((entry["value"], entry["label"]))
    if arch in WEIGHTS_CUSTOM_ARCHS:
        out.append((WEIGHTS_CUSTOM, "Custom native pretrained reference…"))
    return out


def weights_variant_map(arch: str) -> dict[str, str]:
    """{option value: variant} for options tied to a single variant.

    Used to tag <option>s so the JS hides mismatched ones; values absent from
    the map are valid for every variant.
    """
    return {
        entry["value"]: entry["variant"]
        for entry in WEIGHTS_CATALOG.get(arch, [])
        if entry.get("variant")
    }


def weights_res_map(arch: str) -> dict[str, str]:
    """{option value: pretrain resolution} for fixed-resolution catalog options.

    Fixed here means the checkpoint's training resolution doesn't depend on a
    variant selection (unlike the variant-resolved "default" option, whose
    resolution comes from :data:`WEIGHTS_DEFAULT_TRAIN_RES`). Used to tag <option>s
    with ``data-train-res`` so the JS can annotate the label.
    """
    return {
        entry["value"]: entry["train_res"]
        for entry in WEIGHTS_CATALOG.get(arch, [])
        if entry.get("train_res")
    }


def weights_default_res(arch: str):
    """Pretrain resolution of the arch's "COCO pretrained (default)" option.

    Returns a ``{variant: res}`` dict when it depends on the variant, a bare
    string when uniform, or ``None`` when the arch has no default option (RT-DETR).
    """
    return WEIGHTS_DEFAULT_TRAIN_RES.get(arch)


# ---------------------------------------------------------------------------
# Locally re-hosted ByteTrack YOLOX weights
# ---------------------------------------------------------------------------
# ByteTrack (MIT) publishes YOLOX-backbone detectors trained on
# CrowdHuman+MOT17+Cityperson+ETHZ — a person/crowd-detection starting point
# that transfers well to people/aerial data. They are single-class (person), so
# our YOLOX loader keeps the backbone/neck/box heads and re-inits the class head
# (verified: 636/642 tensors load, only head.cls_preds reinit). The checkpoints
# live on Google Drive, which torch.hub can't fetch, so they are re-hosted under
# the project's weights dir by ``manage.py fetch_pretrained_weights``. Keyed by
# our YOLOX variant. Google Drive file ids are from ifzhang/ByteTrack's model zoo.
BYTETRACK_YOLOX: dict[str, dict[str, str]] = {
    "yolox-nano": {"gdrive_id": "1AoN2AxzVwOLM0gJ15bcwqZUpFjlDV1dX",
                   "filename": "bytetrack_nano_mot17.pth.tar"},
    "yolox-tiny": {"gdrive_id": "1LFAl14sql2Q5Y9aNFsX_OqsnIzUD_1ju",
                   "filename": "bytetrack_tiny_mot17.pth.tar"},
    "yolox-s":    {"gdrive_id": "1uSmhXzyV1Zvb4TJJCzpsZOIcw7CCJLxj",
                   "filename": "bytetrack_s_mot17.pth.tar"},
    "yolox-m":    {"gdrive_id": "11Zb0NN_Uu7JwUd9e6Nk8o2_EUfxWqsun",
                   "filename": "bytetrack_m_mot17.pth.tar"},
    "yolox-l":    {"gdrive_id": "1XwfUuCBF4IgWBWK2H7oOhQgEj9Mrb3rz",
                   "filename": "bytetrack_l_mot17.pth.tar"},
    "yolox-x":    {"gdrive_id": "1P4mY0Yyd3PPTybgZkjMYhFri88nTmJX5",
                   "filename": "bytetrack_x_mot17.pth.tar"},
}

# Where re-hosted weights live (relative to the project root, like configs/runs).
WEIGHTS_DIR_REL = "data/training/weights"


def weights_dir() -> str:
    """Absolute directory for re-hosted weights (under the project root)."""
    from django.conf import settings

    return os.path.join(str(settings.BASE_DIR), *WEIGHTS_DIR_REL.split("/"))


def bytetrack_yolox_path(variant: str) -> str:
    """Absolute path a ByteTrack checkpoint for ``variant`` would live at."""
    return os.path.join(weights_dir(), BYTETRACK_YOLOX[variant]["filename"])


def bytetrack_yolox_options() -> list[dict]:
    """ByteTrack YOLOX weights present on disk, as catalog-style entries.

    Existence-gated so the dropdown only offers what's actually been fetched;
    empty until ``manage.py fetch_pretrained_weights`` has run.
    """
    out: list[dict] = []
    for variant in BYTETRACK_YOLOX:
        path = bytetrack_yolox_path(variant)
        if os.path.exists(path):
            size = variant.split("-")[-1]
            out.append({
                "value": path,
                "label": f"ByteTrack person — CrowdHuman+MOT17 ({size})",
                "variant": variant,
                "train_res": "800×1440",  # ByteTrack MOT input size (HxW)
            })
    return out
