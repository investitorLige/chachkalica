"""Read a run's manifest (``run.json`` + ``frames.jsonl``) into rows.

Lenient on purpose: a frame with a problem is still kept when it can be, and the
problem is reported beside it, so a half-right manifest shows up in the console
with its errors instead of not at all. The format is ``docs/synthetic-runs.md``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import PurePosixPath

SCHEMA = "chk.synth/1"
DEFAULT_KNOWN_AT = 0.85


@dataclass
class Parsed:
    meta: dict
    frames: list[dict] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def known_at(meta: dict) -> float:
    try:
        return float(((meta.get("thresholds") or {}).get("known")) or DEFAULT_KNOWN_AT)
    except (TypeError, ValueError):
        return DEFAULT_KNOWN_AT


def detector_threshold(meta: dict) -> float:
    try:
        return float((meta.get("detector") or {}).get("threshold") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def target_classes(meta: dict) -> set[str]:
    det = meta.get("detector") or {}
    if det.get("target_class"):
        return {str(det["target_class"])}
    return {str(c) for c in det.get("classes") or []}


def created_on(meta: dict) -> datetime | None:
    raw = meta.get("created")
    if not raw:
        return None
    try:
        value = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        try:
            value = datetime.strptime(str(raw)[:10], "%Y-%m-%d")
        except ValueError:
            return None
    if value.tzinfo is None:
        from django.utils import timezone

        value = timezone.make_aware(value)
    return value


def _box(raw) -> list[float] | None:
    try:
        box = [float(v) for v in raw]
    except (TypeError, ValueError):
        return None
    if len(box) != 4 or box[2] < box[0] or box[3] < box[1]:
        return None
    return box


def score_of(rec: dict, meta: dict) -> float:
    """The frame's detector score: the manifest's own, else its best detection of
    the target class at or above the detector threshold, else 0 (a miss)."""
    if rec.get("score") is not None:
        try:
            return float(rec["score"])
        except (TypeError, ValueError):
            pass
    targets = target_classes(meta)
    threshold = detector_threshold(meta)
    best = 0.0
    for d in rec.get("detections") or []:
        if targets and str(d.get("cls", "")) not in targets:
            continue
        conf = float(d.get("conf") or 0.0)
        if conf >= threshold and conf > best:
            best = conf
    return best


def is_scored(meta: dict) -> bool:
    """A run launched from the console is generated unscored (``"scored": false``)
    until a scoring job runs the detector over it. Older runs never say: scored."""
    return meta.get("scored") is not False


def bucket_of(score: float | None, failed: bool, known: float, scored: bool = True) -> str:
    if failed:
        return "failed"
    if not scored:
        return "unscored"
    if not score:
        return "missed"
    return "known" if score >= known else "low"


def parse(run_text: str, frames_text: str) -> Parsed:
    try:
        meta = json.loads(run_text)
        if not isinstance(meta, dict):
            raise ValueError("not a JSON object")
    except ValueError as exc:
        return Parsed(meta={}, problems=[f"run.json does not parse: {exc}"])
    out = Parsed(meta=meta)
    if meta.get("schema") not in (None, SCHEMA):
        out.problems.append(f"run.json schema {meta.get('schema')!r}; this Chackalica reads {SCHEMA!r}")
    known = known_at(meta)
    scored = is_scored(meta)
    gen = meta.get("generator") or {}
    seen: set[str] = set()
    for n, line in enumerate(frames_text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError("not a JSON object")
        except ValueError as exc:
            out.problems.append(f"frames.jsonl line {n} does not parse: {exc}")
            continue
        file = str(rec.get("file") or "")
        if not file or file.startswith("/") or ".." in PurePosixPath(file).parts:
            out.problems.append(f"frames.jsonl line {n}: bad file {file!r}")
            continue
        key = str(rec.get("id") or PurePosixPath(file).stem)
        if key in seen:
            out.problems.append(f"frames.jsonl line {n}: id {key!r} repeats; kept the first")
            continue
        seen.add(key)
        dets, bad = [], 0
        for d in rec.get("detections") or []:
            box = _box((d or {}).get("box"))
            if box is None:
                bad += 1
                continue
            dets.append({"cls": str(d.get("cls", "")), "conf": float(d.get("conf") or 0.0), "box": box})
        labels = []
        for d in rec.get("labels") or []:
            box = _box((d or {}).get("box"))
            if box is None:
                bad += 1
                continue
            labels.append({"cls": str(d.get("cls", "")), "box": box})
        if bad:
            out.problems.append(f"frames.jsonl line {n} ({key}): {bad} box(es) not [x1, y1, x2, y2]; dropped")
        failed = bool(rec.get("failed"))
        rec = {**rec, "detections": dets}
        score = None if failed or not scored else score_of(rec, meta)
        out.frames.append({
            "key": key,
            "file": file,
            "index": n,
            "attrs": rec.get("attrs") if isinstance(rec.get("attrs"), dict) else {},
            "metrics": rec.get("metrics") if isinstance(rec.get("metrics"), dict) else {},
            "detections": dets,
            "labels": labels,
            "score": score,
            "bucket": bucket_of(score, failed, known, scored),
            "width": _int(rec.get("width")) or _int(gen.get("width")),
            "height": _int(rec.get("height")) or _int(gen.get("height")),
            "prompt": str(rec.get("prompt") or ""),
            "seed": _int(rec.get("seed")),
            "extra": {k: rec[k] for k in ("negative_prompt", "error", "extra") if rec.get(k)},
        })
    if not out.frames:
        out.problems.append("frames.jsonl has no frames")
    return out


def _int(v) -> int | None:
    try:
        return int(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None
