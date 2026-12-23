"""Synthetic image runs on this machine, served read-only to Django.

A node installed on the image-generation box (``install.sh`` with
``NODE_SYNTH_DIR=/path/to/delivery``) gets that folder bind-mounted read-only at
``BUILDNODE_SYNTH_DIR`` (default ``/synth``). Each sub-folder is one delivered run.
A run Django can read carries a manifest beside its images:

    <run>/run.json      what the run was: recipe, generator, detector, thresholds
    <run>/frames.jsonl  one JSON object per image: attributes, detector score, boxes
    <run>/images/...    the frames (any layout; frames.jsonl names each file)

The format is ``chachkalica/docs/synthetic-runs.md``; ``buildnode/synth_kit/``
is a dependency-free helper the generation scripts import to write it.

This module never interprets a manifest. It lists runs, hands the manifest over
verbatim, serves single images (optionally as a cached JPEG thumbnail), and
streams a tar of named files for a migration. Django does the parsing, so a
format change needs no node redeploy.

    GET  /synth/runs                       -> every run folder, with or without a manifest
    GET  /synth/runs/{run}                 -> run.json + frames.jsonl, raw
    GET  /synth/runs/{run}/file/{path}     -> one file; ?thumb=<px> for a JPEG thumbnail
    POST /synth/runs/{run}/archive         -> {"files": [...]} -> an uncompressed tar stream

Launching generation and scoring (``BUILDNODE_SYNTH_SPOOL``, default
``/synth-spool``, mounted read-write from ``NODE_SYNTH_SPOOL`` on the host):
the node never runs the generation scripts itself. It drops a job into the spool, and
``chk_runner.py``, running on the host as the engineer, picks it up and runs his
script with the job's params. The runner writes the job's status, progress and
log back into the same folder:

    <spool>/jobs/<id>/job.json        written here: {"id", "kind", "params", "created"}
    <spool>/jobs/<id>/status.json     written by the runner: state, exit code, run_dir…
    <spool>/jobs/<id>/progress.json   written by the script through chk_synth.progress()
    <spool>/jobs/<id>/log.txt         the script's stdout + stderr
    <spool>/jobs/<id>/result.json     what the script produced (a training: the LoRA file)
    <spool>/jobs/<id>/cancel          written here to ask the runner to stop it
    <spool>/runner.json               the runner's heartbeat

    PUT  /synth/data/{id}                  -> a training's images + captions (a tar), unpacked
                                              into <spool>/data/<id>/ BEFORE its job is queued
    POST /synth/jobs                       -> queue {"id", "kind", "params"}
    GET  /synth/jobs                       -> every job's state + the runner's heartbeat
    GET  /synth/jobs/{id}?log=<bytes>      -> one job, with the tail of its log
    POST /synth/jobs/{id}/cancel           -> ask the runner to stop it
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import shutil
import tarfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from .auth import require_token

log = logging.getLogger("buildnode.synth")

router = APIRouter(prefix="/synth", dependencies=[Depends(require_token)])

SYNTH_DIR = Path(os.environ.get("BUILDNODE_SYNTH_DIR", "/synth"))
#: Thumbnails are cached here, keyed by the source file's path, size and mtime.
THUMB_DIR = Path(os.environ.get("BUILDNODE_SYNTH_THUMBS", "/var/lib/buildnode/synth-thumbs"))

RUN_FILE = "run.json"
FRAMES_FILE = "frames.jsonl"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
THUMB_SIZES = (160, 320, 480, 640, 960)
#: A frames.jsonl past this is a mistake, not a run; refuse rather than hold it in memory.
MAX_MANIFEST_BYTES = 64 * 1024 * 1024

SPOOL_DIR = Path(os.environ.get("BUILDNODE_SYNTH_SPOOL", "/synth-spool"))
JOB_KINDS = ("generate", "score", "train")
#: A training's upload: a small dataset, not a delivery.
MAX_DATA_BYTES = 8 * 1024 ** 3
#: The runner writes its heartbeat every few seconds; older than this, it is down.
RUNNER_STALE_S = 30
_JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

_thumb_lock = threading.Lock()


def enabled() -> bool:
    return SYNTH_DIR.is_dir()


def describe() -> Dict[str, Any]:
    """The ``synth`` block of ``/health``."""
    if not enabled():
        return {"enabled": False}
    try:
        runs = sum(1 for p in SYNTH_DIR.iterdir() if p.is_dir() and not p.name.startswith("."))
    except OSError as exc:
        return {"enabled": True, "error": str(exc)}
    return {"enabled": True, "root": str(SYNTH_DIR), "runs": runs, "jobs": _jobs_describe()}


def jobs_enabled() -> bool:
    return SPOOL_DIR.is_dir() and os.access(SPOOL_DIR, os.W_OK)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def runner_state() -> Dict[str, Any]:
    """The runner's heartbeat, and whether it is fresh."""
    beat = _read_json(SPOOL_DIR / "runner.json") or {}
    age = time.time() - float(beat.get("at") or 0) if beat else None
    return {**beat, "alive": age is not None and age < RUNNER_STALE_S,
            "age_s": None if age is None else round(age, 1)}


def _jobs_describe() -> Dict[str, Any]:
    if not jobs_enabled():
        return {"enabled": False}
    r = runner_state()
    return {"enabled": True, "runner": {"alive": r["alive"], "age_s": r["age_s"],
                                        "kinds": r.get("kinds") or [], "busy": r.get("busy")}}


# ── paths ────────────────────────────────────────────────────────────────────


def _require_enabled() -> None:
    if not enabled():
        raise HTTPException(
            status_code=404,
            detail=f"No synthetic runs on this node ({SYNTH_DIR} is not mounted). "
                   "Reinstall it with NODE_SYNTH_DIR set.",
        )


def _run_dir(run: str) -> Path:
    _require_enabled()
    if not run or run.startswith(".") or "/" in run or "\\" in run or run in ("..",):
        raise HTTPException(status_code=400, detail="Bad run name.")
    path = SYNTH_DIR / run
    if not path.is_dir():
        raise HTTPException(status_code=404, detail=f"No run {run!r}.")
    return path


def _inside(run_dir: Path, rel: str) -> Path:
    """``rel`` resolved under ``run_dir``; 400 if it would leave it."""
    rel = (rel or "").lstrip("/")
    target = (run_dir / rel).resolve()
    root = run_dir.resolve()
    if target != root and root not in target.parents:
        raise HTTPException(status_code=400, detail=f"{rel!r} is outside the run.")
    return target


def _digest(*paths: Path) -> str:
    """Changes whenever any of the files is rewritten. Cheap: size + mtime only."""
    h = hashlib.sha1()
    for p in paths:
        try:
            st = p.stat()
            h.update(f"{p.name}:{st.st_size}:{st.st_mtime_ns};".encode())
        except OSError:
            h.update(f"{p.name}:-;".encode())
    return h.hexdigest()[:16]


def _count_images(run_dir: Path) -> int:
    n = 0
    for _root, _dirs, files in os.walk(run_dir):
        n += sum(1 for f in files if Path(f).suffix.lower() in IMAGE_EXT)
    return n


def _summary(run_dir: Path) -> Dict[str, Any]:
    run_file, frames_file = run_dir / RUN_FILE, run_dir / FRAMES_FILE
    has = run_file.is_file() and frames_file.is_file()
    out: Dict[str, Any] = {
        "id": run_dir.name,
        "has_manifest": has,
        "missing": [f for f, p in ((RUN_FILE, run_file), (FRAMES_FILE, frames_file)) if not p.is_file()],
        "digest": _digest(run_file, frames_file) if has else "",
        "mtime": run_dir.stat().st_mtime,
        "images": _count_images(run_dir),
    }
    if run_file.is_file():
        try:
            meta = json.loads(run_file.read_text(encoding="utf-8"))
            out["title"] = meta.get("title") or ""
            out["created"] = meta.get("created") or ""
        except (OSError, ValueError) as exc:
            out["error"] = f"run.json does not parse: {exc}"
    return out


# ── routes ───────────────────────────────────────────────────────────────────


@router.get("/runs")
def list_runs() -> Dict[str, Any]:
    _require_enabled()
    runs: List[Dict[str, Any]] = []
    for path in sorted(SYNTH_DIR.iterdir()):
        if not path.is_dir() or path.name.startswith("."):
            continue
        try:
            runs.append(_summary(path))
        except OSError as exc:
            runs.append({"id": path.name, "has_manifest": False, "error": str(exc)})
    return {"root": str(SYNTH_DIR), "runs": runs}


@router.get("/runs/{run}")
def get_run(run: str) -> Dict[str, Any]:
    run_dir = _run_dir(run)
    run_file, frames_file = run_dir / RUN_FILE, run_dir / FRAMES_FILE
    for p in (run_file, frames_file):
        if not p.is_file():
            raise HTTPException(status_code=409, detail=f"{run} has no {p.name} yet.")
    if frames_file.stat().st_size > MAX_MANIFEST_BYTES:
        raise HTTPException(status_code=413, detail=f"{FRAMES_FILE} is too large.")
    return {
        "id": run,
        "digest": _digest(run_file, frames_file),
        "run": run_file.read_text(encoding="utf-8"),
        "frames": frames_file.read_text(encoding="utf-8"),
    }


def _thumb(src: Path, size: int) -> Path:
    from PIL import Image  # the full node image has Pillow; a slim one serves originals

    st = src.stat()
    key = hashlib.sha1(f"{src}:{st.st_size}:{st.st_mtime_ns}:{size}".encode()).hexdigest()
    out = THUMB_DIR / key[:2] / f"{key}.jpg"
    if out.is_file():
        return out
    with _thumb_lock:
        if out.is_file():
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail((size, size))
            tmp = out.with_suffix(".tmp")
            im.save(tmp, "JPEG", quality=82)
            os.replace(tmp, out)
    return out


@router.get("/runs/{run}/file/{path:path}")
def get_file(run: str, path: str, thumb: Optional[int] = Query(default=None)):
    target = _inside(_run_dir(run), path)
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"No file {path!r} in {run}.")
    if thumb:
        size = min(THUMB_SIZES, key=lambda s: abs(s - thumb))
        try:
            return FileResponse(_thumb(target, size), media_type="image/jpeg",
                                headers={"Cache-Control": "max-age=86400"})
        except ImportError:
            pass
        except Exception as exc:  # a corrupt image: say so, don't 500
            raise HTTPException(status_code=422, detail=f"Cannot read {path}: {exc}")
    return FileResponse(target)


class ArchiveRequest(BaseModel):
    files: List[str]


def _tar_stream(run_dir: Path, files: List[Path]):
    """Yield an uncompressed tar of ``files`` (paths relative to the run) in chunks.

    Uncompressed on purpose: the frames are PNG/JPEG already, and gzip on a
    1 GbE link costs CPU for a few percent.
    """
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w|") as tar:
        for f in files:
            tar.add(str(f), arcname=str(f.relative_to(run_dir.resolve())), recursive=False)
            if buf.tell() > 1 << 20:
                yield buf.getvalue()
                buf.seek(0)
                buf.truncate()
    yield buf.getvalue()


@router.post("/runs/{run}/archive")
def archive(run: str, body: ArchiveRequest):
    run_dir = _run_dir(run)
    files: List[Path] = []
    missing: List[str] = []
    for rel in body.files:
        target = _inside(run_dir, rel)
        (files if target.is_file() else missing).append(target if target.is_file() else rel)
    if missing:
        raise HTTPException(status_code=404, detail={"missing": missing[:50], "count": len(missing)})
    return StreamingResponse(_tar_stream(run_dir, files), media_type="application/x-tar")


# ── launching (the spool) ────────────────────────────────────────────────────


class JobRequest(BaseModel):
    id: str
    kind: str
    params: Dict[str, Any]


def _require_jobs() -> Path:
    if not jobs_enabled():
        raise HTTPException(
            status_code=404,
            detail=f"This node cannot launch runs ({SPOOL_DIR} is not mounted writable). "
                   "Reinstall it with NODE_SYNTH_DIR set; the installer creates the spool.",
        )
    return SPOOL_DIR / "jobs"


def _job_dir(job_id: str) -> Path:
    if not _JOB_ID.match(job_id or ""):
        raise HTTPException(status_code=400, detail="Bad job id.")
    return _require_jobs() / job_id


def _job_state(d: Path, log_bytes: int = 0) -> Dict[str, Any]:
    job = _read_json(d / "job.json") or {}
    status = _read_json(d / "status.json") or {}
    out: Dict[str, Any] = {
        "id": d.name,
        "kind": job.get("kind"),
        "created": job.get("created"),
        "state": status.get("state") or "queued",
        "status": status,
        "progress": _read_json(d / "progress.json"),
        "result": _read_json(d / "result.json"),
        "cancel_requested": (d / "cancel").exists(),
    }
    if log_bytes:
        log_file = d / "log.txt"
        try:
            size = log_file.stat().st_size
            with log_file.open("rb") as fh:
                fh.seek(max(0, size - log_bytes))
                out["log"] = fh.read().decode("utf-8", "replace")
            out["log_size"] = size
        except OSError:
            out["log"] = ""
    return out


@router.post("/jobs")
def submit_job(body: JobRequest) -> Dict[str, Any]:
    if body.kind not in JOB_KINDS:
        raise HTTPException(status_code=400, detail=f"kind must be one of {JOB_KINDS}.")
    folder = str(body.params.get("folder") or "")
    if not folder or folder.startswith(".") or "/" in folder or "\\" in folder:
        raise HTTPException(status_code=400, detail="params.folder must be a plain folder name.")
    if body.kind == "generate" and SYNTH_DIR.is_dir() and (SYNTH_DIR / folder).exists():
        raise HTTPException(status_code=409, detail=f"{folder} already exists in the delivery folder.")
    if body.kind == "score" and SYNTH_DIR.is_dir() and not (SYNTH_DIR / folder).is_dir():
        raise HTTPException(status_code=404, detail=f"No run {folder!r} to score.")
    if body.kind == "train" and not (_data_dir(body.id)).is_dir():
        raise HTTPException(status_code=409, detail="Upload the training images (PUT /synth/data/<id>) first.")
    d = _job_dir(body.id)
    if d.exists():
        raise HTTPException(status_code=409, detail=f"Job {body.id} already exists.")
    d.parent.mkdir(parents=True, exist_ok=True)
    tmp = d.parent / f".{body.id}.tmp"
    tmp.mkdir()
    # The runner runs as the engineer, not root: it must be able to write here.
    os.chmod(tmp, 0o777)
    (tmp / "job.json").write_text(json.dumps({
        "id": body.id, "kind": body.kind, "params": body.params,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(tmp / "job.json", 0o666)
    os.replace(tmp, d)  # appears whole, or not at all
    log.info("queued synth job %s (%s %s)", body.id, body.kind, folder)
    return {**_job_state(d), "runner": runner_state()}


def _data_dir(job_id: str) -> Path:
    if not _JOB_ID.match(job_id or ""):
        raise HTTPException(status_code=400, detail="Bad job id.")
    return _require_jobs().parent / "data" / job_id


@router.put("/data/{job_id}")
async def put_data(job_id: str, request: Request) -> Dict[str, Any]:
    """Unpack a training's tar (flat: images + one .txt caption each) into the spool."""
    dest = _data_dir(job_id)
    if dest.exists():
        raise HTTPException(status_code=409, detail=f"Data for {job_id} already exists.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(dest.parent, 0o777)
    tmp_tar = dest.parent / f".{job_id}.tar"
    size = 0
    try:
        with tmp_tar.open("wb") as fh:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_DATA_BYTES:
                    raise HTTPException(status_code=413, detail="Training data too large.")
                fh.write(chunk)
        staging = dest.parent / f".{job_id}.part"
        shutil.rmtree(staging, ignore_errors=True)  # a failed earlier upload
        staging.mkdir()
        n = 0
        with tarfile.open(tmp_tar) as tar:
            for member in tar:
                name = member.name
                if not member.isfile() or "/" in name or "\\" in name or name.startswith(".") or name in ("", ".."):
                    continue  # flat files only: nothing may land outside the folder
                src = tar.extractfile(member)
                with (staging / name).open("wb") as out:
                    while True:
                        buf = src.read(1 << 20)
                        if not buf:
                            break
                        out.write(buf)
                os.chmod(staging / name, 0o666)
                n += 1
        os.chmod(staging, 0o777)
        os.replace(staging, dest)
    except tarfile.TarError as exc:
        raise HTTPException(status_code=400, detail=f"Bad tar: {exc}")
    finally:
        tmp_tar.unlink(missing_ok=True)
    log.info("training data for %s: %d file(s), %d bytes", job_id, n, size)
    return {"id": job_id, "files": n, "bytes": size}


@router.get("/jobs")
def list_jobs() -> Dict[str, Any]:
    root = _require_jobs()
    jobs = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if d.is_dir() and not d.name.startswith("."):
                jobs.append(_job_state(d))
    return {"runner": runner_state(), "jobs": jobs}


@router.get("/jobs/{job_id}")
def get_job(job_id: str, log: int = Query(default=20000, ge=0, le=2_000_000)) -> Dict[str, Any]:
    d = _job_dir(job_id)
    if not d.is_dir():
        raise HTTPException(status_code=404, detail=f"No job {job_id}.")
    return {**_job_state(d, log_bytes=log), "runner": runner_state()}


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> Dict[str, Any]:
    d = _job_dir(job_id)
    if not d.is_dir():
        raise HTTPException(status_code=404, detail=f"No job {job_id}.")
    (d / "cancel").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    os.chmod(d / "cancel", 0o666)
    return _job_state(d)
