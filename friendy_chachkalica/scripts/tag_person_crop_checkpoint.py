#!/usr/bin/env python3
"""Re-tag a checkpoint trained on a pre-letterboxed person-crop dataset so it
describes the input regime it actually expects.

``build_person_crop_dataset.py`` letterboxes every crop *on disk*: aspect
preserved, longest side at ``--letterbox-size``, anchored top-left on a square
canvas padded with grey 114. The adapter then receives images that are already
square, so its own ``_resize_image_with_scale`` short-circuits and the run
records nothing about the letterbox — ``model_config.params`` comes out of
training saying ``resize_mode`` is the default ``"stretch"``.

That is a trap at export time. ``onnx_export.cli`` rebuilds the adapter from
exactly those params and writes the meta from it, so the bundle would tell the
service to *stretch* each person crop onto the canvas: the right canvas size,
the wrong geometry, and a subject squashed along whichever axis the letterbox
had preserved. The model still emits boxes, and they still land roughly on
people, which is what makes it worth catching here rather than in the field.

This writes a copy whose ``params`` name the regime the pixels were built with:

    resize_mode:       letterbox     — aspect-preserved, padded bottom-right
    letterbox_pad_rgb: 114/255 x3    — the dataset's own pad colour

Training state (optimizer/scheduler/scaler) is dropped: this is an export
artifact, not a resume point. The source checkpoint is never modified, so
resuming still works from it.

    python friendy_chachkalica/scripts/tag_person_crop_checkpoint.py \\
      --checkpoint /app/data/training/runs/<run>/<sub>/last.pt \\
      --out /app/data/training/runs/exports/weapon/weapon_dfine_xl_people_crop.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import torch

# Must match build_person_crop_dataset.LETTERBOX_PAD_VALUE, expressed in the
# [0, 1] scale the adapters are fed in (chachak divides pixels by 255).
DEFAULT_PAD_RGB = (114.0 / 255.0,) * 3

# Keys worth carrying into an export-only checkpoint. The three *_state_dict
# keys left out are training-resume state and account for most of the file.
KEPT_KEYS = ("epoch", "model_name", "model_config", "init_checkpoint",
             "train_dataset", "model_state_dict", "best_score", "best_metric")


def tag_checkpoint(
    checkpoint_path: Path,
    out_path: Path,
    *,
    letterbox_size: int,
    pad_rgb: Sequence[float],
    keep_history: bool = False,
) -> dict:
    # weights_only=False for the same reason onnx_export.cli uses it: this is
    # one of our own training checkpoints, whose model_config can carry numpy
    # scalars that torch >= 2.6's default rejects.
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    model_config = dict(state.get("model_config") or {})
    params = dict(model_config.get("params") or {})

    previous_mode = params.get("resize_mode", "stretch")
    params["resize_mode"] = "letterbox"
    params["letterbox_pad_rgb"] = [float(v) for v in pad_rgb]
    # The canvas the dataset was built at. Already correct on every run seen so
    # far, but the two have to agree or the service resizes to a canvas the
    # model never saw, so pin it rather than trust it.
    params["input_max_size"] = int(letterbox_size)
    model_config["params"] = params

    tagged = {key: state[key] for key in KEPT_KEYS if key in state}
    if keep_history and "history" in state:
        tagged["history"] = state["history"]
    tagged["model_config"] = model_config

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tagged, out_path)

    report = {
        "source": str(checkpoint_path),
        "output": str(out_path),
        "resize_mode": f"{previous_mode} -> letterbox",
        "letterbox_pad_rgb": params["letterbox_pad_rgb"],
        "input_max_size": params["input_max_size"],
        "classes": (state.get("train_dataset") or {}).get("classes"),
        "dropped": sorted(set(state) - set(tagged)),
        "source_mb": round(checkpoint_path.stat().st_size / 1e6, 1),
        "output_mb": round(out_path.stat().st_size / 1e6, 1),
    }
    print(json.dumps(report, indent=2))
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--letterbox-size", type=int, default=640,
        help="Square canvas the crops were built at (build_report.json's letterbox_size).",
    )
    parser.add_argument(
        "--pad-rgb", type=float, nargs=3, default=list(DEFAULT_PAD_RGB), metavar=("R", "G", "B"),
        help="Letterbox pad colour in [0, 1] (build_report.json's letterbox_pad_value / 255).",
    )
    parser.add_argument(
        "--keep-history", action="store_true",
        help="Carry the per-epoch metrics history into the export checkpoint.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    tag_checkpoint(
        args.checkpoint, args.out,
        letterbox_size=args.letterbox_size,
        pad_rgb=args.pad_rgb,
        keep_history=args.keep_history,
    )


if __name__ == "__main__":
    main()
