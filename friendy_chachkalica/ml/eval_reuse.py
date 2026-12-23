"""Reuse an eval's earlier predictions when it is run again.

An eval of a dataset goes stale when the dataset changes: labels are edited, or
images are added (``fleet`` "Merge into an existing dataset"). Neither needs the
model to look at an image it has already predicted -- labels only change the
*scoring*, and an added image is the only one with no prediction yet. So a
re-run of an eval whose previous ``eval_predictions.pt`` is still there runs the
model on the images that file does not cover, takes the rest from it, and then
scores *every* image against the labels on disk now. The metrics, hard images
and match table it writes are exactly those of a full run.

The earlier predictions are only trusted when nothing that shapes a prediction
changed: the checkpoint(s) (path, size and mtime), the score / NMS thresholds
and the class spaces. That is recorded beside the predictions as
``eval_predictions.key.json``; a run from before this file existed has none, and
is trusted only when its ``eval_result.yaml`` names the same checkpoint and is
newer than both the checkpoint and the request (nothing changed since it ran).

File dance, so a run that dies half way does not lose what it reused: at start
the old predictions are moved to ``eval_predictions.prior.pt`` (with their key);
a retry finds them there; a successful run writes a fresh key and deletes the
prior file. ``reuse_predictions: false`` in the request forces a full run.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml

PREDICTIONS = "eval_predictions.pt"
KEY = "eval_predictions.key.json"
PRIOR = "eval_predictions.prior.pt"
PRIOR_KEY = "eval_predictions.prior.key.json"

#: Bumped when the prediction step itself changes in a way that makes stored
#: predictions incomparable with fresh ones.
KEY_VERSION = 1


def _stat(path: str) -> Dict[str, Any]:
    try:
        st = os.stat(path)
    except OSError:
        return {"path": str(path), "missing": True}
    return {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def prediction_key(request: Dict[str, Any]) -> Dict[str, Any]:
    """What a stored prediction depends on, from an eval request."""
    checkpoints = [request["checkpoint_path"], *(request.get("extra_checkpoints") or [])]
    return {
        "version": KEY_VERSION,
        "checkpoints": [_stat(p) for p in checkpoints],
        "score_threshold": request.get("score_threshold", 0.001),
        "map_score_threshold": request.get("map_score_threshold"),
        "nms_threshold": request.get("nms_threshold"),
        "operating_nms_threshold": request.get("operating_nms_threshold"),
        "classes": request.get("classes"),
        "class_map": request.get("class_map"),
    }


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _legacy_trusted(output_dir: Path, request: Dict[str, Any],
                    request_path: Optional[Path]) -> tuple[bool, str]:
    """Whether key-less predictions from an older run can be trusted."""
    if request.get("extra_checkpoints"):
        return False, "combined eval without a prediction key"
    result_path = output_dir / "eval_result.yaml"
    try:
        result = yaml.safe_load(result_path.read_text()) or {}
        result_mtime = result_path.stat().st_mtime_ns
    except (OSError, yaml.YAMLError):
        return False, "no eval_result.yaml to vouch for them"
    if str(Path(str(result.get("checkpoint")))) != str(Path(str(request["checkpoint_path"]))):
        return False, "they came from a different checkpoint"
    ckpt = _stat(request["checkpoint_path"])
    if ckpt.get("missing") or ckpt["mtime_ns"] > result_mtime:
        return False, "the checkpoint changed since they were made"
    if request_path is not None:
        try:
            if request_path.stat().st_mtime_ns > result_mtime:
                return False, "the request changed since they were made"
        except OSError:
            pass
    return True, ""


def prepare(output_dir: str | Path, request: Dict[str, Any],
            request_path: Optional[str | Path] = None) -> Optional[Dict[str, Dict[str, Any]]]:
    """Set aside this eval's earlier predictions and return the reusable ones.

    Returns ``{image filename: record}`` or None (full run). Logs why.
    """
    output_dir = Path(output_dir)
    current = output_dir / PREDICTIONS
    prior = output_dir / PRIOR
    key = prediction_key(request)

    if request.get("reuse_predictions") is False:
        print("[eval] Prediction reuse off for this request: predicting every image")
        return None

    if current.exists():
        stored = _read_json(output_dir / KEY)
        if stored is not None:
            trusted, why = stored == key, "the checkpoint or thresholds changed"
        else:
            trusted, why = _legacy_trusted(
                output_dir, request, Path(request_path) if request_path else None)
        if not trusted:
            print(f"[eval] Not reusing earlier predictions: {why}")
            return None
        os.replace(current, prior)
        (output_dir / PRIOR_KEY).write_text(json.dumps(key, sort_keys=True), encoding="utf-8")
        (output_dir / KEY).unlink(missing_ok=True)
    elif prior.exists():
        # A previous re-run died after setting them aside.
        if _read_json(output_dir / PRIOR_KEY) != key:
            print("[eval] Not reusing set-aside predictions: the checkpoint or thresholds changed")
            return None
    else:
        return None

    try:
        records = torch.load(prior, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001 — a bad file just means a full run
        print(f"[eval] Not reusing earlier predictions: unreadable {prior} ({exc})")
        return None
    reusable = {}
    for record in records or []:
        image_path = record.get("image_path") if isinstance(record, dict) else None
        if image_path:
            reusable[Path(str(image_path)).name] = record
    print(f"[eval] Earlier predictions available for {len(reusable)} image(s)")
    return reusable


def finish(output_dir: str | Path, request: Dict[str, Any]) -> None:
    """After a successful run: key the new predictions, drop the set-aside ones."""
    output_dir = Path(output_dir)
    if (output_dir / PREDICTIONS).exists():
        (output_dir / KEY).write_text(
            json.dumps(prediction_key(request), sort_keys=True), encoding="utf-8")
    (output_dir / PRIOR).unlink(missing_ok=True)
    (output_dir / PRIOR_KEY).unlink(missing_ok=True)


def lookup(reuse: Optional[Dict[str, Dict[str, Any]]], target: Dict[str, Any]):
    """The stored prediction for one loader target, or None when it must be predicted.

    Matched by image filename, and only when the stored original size agrees
    (an image replaced under the same name is predicted again).
    """
    if not reuse:
        return None
    image_path = target.get("image_path")
    if not image_path:
        return None
    record = reuse.get(Path(str(image_path)).name)
    if record is None or record.get("predictions") is None:
        return None
    stored, current = record.get("orig_size"), target.get("orig_size")
    if stored is not None and current is not None:
        if _as_list(stored) != _as_list(current):
            return None
    return record["predictions"]


def _as_list(value) -> List:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [int(v) for v in value] if isinstance(value, (list, tuple)) else [value]
