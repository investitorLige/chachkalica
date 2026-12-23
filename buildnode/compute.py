"""The compute half of a *full* build node: train and evaluate on this machine's GPU.

A slim build node only compiles engines. The full image (``buildnode/Dockerfile.full``)
is built on the trainer image, so it carries the whole torch stack and runs the
ordinary trainer service (``friendy_chachkalica/service.py``) on 127.0.0.1 inside
the same container. This module is what makes that trainer usable from another
machine:

* **File sync.** The trainer takes absolute paths (``/app/data/source/...``) and
  opens them as-is — on the Django box every container shares one disk. Here the
  node keeps its own copy of exactly the files a job names, at exactly the same
  paths, so configs run unmodified. Django asks for a manifest, uploads what is
  missing or changed, deletes what it no longer has (a dataset that lost images
  must lose them here too, or the node trains on different data), and pulls the
  job's output back the same way. Inputs stay as a cache for the next job; output
  directories are released once Django has them.

* **Trainer proxy.** ``/fc/<path>`` forwards to the local trainer, so Django drives
  a node with exactly the API it drives its own trainer with — same launch, same
  poll, same stop — only the base URL changes.

Enabled by ``BUILDNODE_COMPUTE=1`` (the full image sets it). Every route sits behind
the node's bearer token like the rest of the service.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, Response
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from . import settings
from .auth import require_token

log = logging.getLogger("buildnode.compute")

router = APIRouter(dependencies=[Depends(require_token)])

ENABLED = os.environ.get("BUILDNODE_COMPUTE", "") not in ("", "0")
TRAINER_URL = os.environ.get("BUILDNODE_TRAINER_URL", "http://127.0.0.1:8200").rstrip("/")
#: The VLM backend (``chachkalica/ml_backends/vlm/service.py``) in this container,
#: for VLM evals: Django posts each frame to ``/vlm/infer`` here.
VLM_URL = os.environ.get("BUILDNODE_VLM_URL", "http://127.0.0.1:9091").rstrip("/")
#: The DeepStream runner (``deepstream/dsrunner/server.py``) in the node's second
#: container (``deepstream/Dockerfile.node``), on this machine's loopback; empty
#: when the node was installed without one. ``/ds/*`` forwards to it.
DS_URL = os.environ.get("BUILDNODE_DS_URL", "").rstrip("/")
#: An engine compile for an eval runs synchronously behind ``/ds/models/build``.
DS_BUILD_TIMEOUT = 3600
#: Where an uploaded frame is written for the VLM backend to open by path.
VLM_FRAMES = os.environ.get("BUILDNODE_VLM_FRAMES", "/app/data/vlm_frames")

#: The only trees the sync may read, write or delete under. They are the paths the
#: Django side's containers share, mounted here as the node's own volumes.
ROOTS = tuple(
    os.path.normpath(p)
    for p in os.environ.get("BUILDNODE_COMPUTE_ROOTS", "/app/data:/app/models").split(":")
    if p.strip()
)

#: Trainer endpoints the proxy forwards. The job lifecycle only: the interactive
#: endpoints (predict, match tables, label promotion) stay on the Django box's own
#: trainer, where the files they read already are.
_PROXY_PREFIXES = (
    "health", "train", "train_ddp", "runs/", "eval", "evals/", "pipeline", "pipelines/",
    "video_eval", "video_evals/",
)
_LAUNCHES = {"train", "train_ddp", "eval", "pipeline", "video_eval"}

#: The interface multi-GPU (DDP) traffic goes over; default: the default route's.
NET_IFACE = os.environ.get("BUILDNODE_NET_IFACE", "").strip()


# ── paths ────────────────────────────────────────────────────────────────────


def _inside(path: str, *, allow_root: bool = False) -> str:
    """Normalize ``path`` and require it to sit inside one of ``ROOTS``.

    Logical containment on the normalized string, deliberately not ``resolve()``:
    the roots are mount points, and the question is "is this name under one",
    not where a symlink inside it happens to point (links are checked on their own
    in ``_check_link``).
    """
    if not isinstance(path, str) or not path.startswith("/"):
        raise HTTPException(status_code=400, detail=f"expected an absolute path, got {path!r}")
    norm = os.path.normpath(path)
    for root in ROOTS:
        if norm == root:
            if allow_root:
                return norm
            raise HTTPException(status_code=400, detail=f"refusing to operate on a whole root: {norm}")
        if norm.startswith(root + "/"):
            return norm
    raise HTTPException(status_code=400, detail=f"{norm} is outside this node's data roots {ROOTS}")


def _root_of(norm: str) -> str:
    for root in ROOTS:
        if norm == root or norm.startswith(root + "/"):
            return root
    raise ValueError(norm)


def _check_link(path: str, target: str) -> None:
    """A synced symlink (the Hugging Face cache is made of them) must point inside
    the same root, relatively. Anything else is refused."""
    if target.startswith("/"):
        raise HTTPException(status_code=400, detail=f"absolute symlink refused: {path} -> {target}")
    resolved = os.path.normpath(os.path.join(os.path.dirname(path), target))
    root = _root_of(path)
    if not resolved.startswith(root + "/"):
        raise HTTPException(status_code=400, detail=f"symlink escapes {root}: {path} -> {target}")


def _walk(top: str, exclude: Iterable[str]) -> Dict[str, Any]:
    """``{path: [size, mtime]}`` for files and ``{path: target}`` for links under ``top``.

    ``top`` may itself be a file. mtime is whole seconds: that is what a tar header
    carries, so it is the resolution both sides can agree on after a transfer.
    """
    exclude = tuple(exclude)
    files: Dict[str, list] = {}
    links: Dict[str, str] = {}

    def visit(path: str) -> None:
        if path.endswith(exclude) if exclude else False:
            return
        if os.path.islink(path):
            links[path] = os.readlink(path)
            return
        try:
            st = os.stat(path)
        except OSError:
            return
        files[path] = [st.st_size, int(st.st_mtime)]

    if os.path.islink(top) or os.path.isfile(top):
        visit(top)
    elif os.path.isdir(top):
        for dirpath, dirnames, filenames in os.walk(top):
            # A link to a directory shows up in dirnames; record it as a link and
            # don't descend (os.walk would not follow it anyway).
            keep = []
            for name in dirnames:
                full = os.path.join(dirpath, name)
                if os.path.islink(full):
                    visit(full)
                else:
                    keep.append(name)
            dirnames[:] = keep
            for name in filenames:
                visit(os.path.join(dirpath, name))
    return {"files": files, "links": links}


# ── health ───────────────────────────────────────────────────────────────────


def trainer_health() -> Dict[str, Any]:
    try:
        resp = httpx.get(f"{TRAINER_URL}/health", timeout=3)
        resp.raise_for_status()
        return {"reachable": True, **resp.json()}
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return {"reachable": False, "error": str(exc)[:300]}


def trainer_active() -> int:
    body = trainer_health()
    return int(body.get("active") or 0) if body.get("reachable") else 0


def vlm_health() -> Dict[str, Any]:
    try:
        resp = httpx.get(f"{VLM_URL}/health", timeout=3)
        resp.raise_for_status()
        return {"reachable": True, **resp.json()}
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return {"reachable": False, "error": str(exc)[:300]}


def ds_health() -> Dict[str, Any]:
    """The DeepStream runner's ``/health`` (``running``: the eval id it is busy
    with), or ``{"reachable": False}`` -- also when this node has none."""
    if not DS_URL:
        return {"reachable": False, "installed": False}
    try:
        resp = httpx.get(f"{DS_URL}/health", timeout=3)
        resp.raise_for_status()
        return {"reachable": True, "installed": True, **resp.json()}
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return {"reachable": False, "installed": True, "error": str(exc)[:300]}


def ds_running() -> Optional[str]:
    body = ds_health()
    return body.get("running") if body.get("reachable") else None


def _default_route_iface() -> Optional[str]:
    try:
        with open("/proc/net/route", encoding="ascii") as handle:
            for line in handle.readlines()[1:]:
                fields = line.split()
                if len(fields) > 1 and fields[1] == "00000000":
                    return fields[0]
    except OSError:
        pass
    return None


def _iface_ip(iface: str) -> Optional[str]:
    import fcntl
    import socket
    import struct

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            packed = fcntl.ioctl(sock.fileno(), 0x8915,  # SIOCGIFADDR
                                 struct.pack("256s", iface[:15].encode()))
        return socket.inet_ntoa(packed[20:24])
    except OSError:
        return None


def net_info() -> Dict[str, Any]:
    """``{iface, ip, link_mbps}`` of the LAN interface, for multi-GPU runs: the
    interface NCCL is told to use, the address peers reach this node on, and
    the link speed the pool shows. Meaningful with host networking only (the
    node container runs ``--network host``); a bridged container reports its
    own veth."""
    iface = NET_IFACE or _default_route_iface()
    if not iface:
        return {"iface": None, "ip": None, "link_mbps": None}
    try:
        speed = int(Path(f"/sys/class/net/{iface}/speed").read_text().strip())
    except (OSError, ValueError):
        speed = None
    return {"iface": iface, "ip": _iface_ip(iface),
            "link_mbps": speed if speed is not None and speed > 0 else None}


def describe() -> Dict[str, Any]:
    """The ``compute`` block of ``/health``."""
    out: Dict[str, Any] = {"enabled": ENABLED}
    if not ENABLED:
        return out
    out["trainer"] = trainer_health()
    out["vlm"] = vlm_health()
    out["deepstream"] = ds_health()
    out["net"] = net_info()
    out["roots"] = list(ROOTS)
    free = {}
    for root in ROOTS:
        try:
            free[root] = shutil.disk_usage(root).free // (1024 * 1024)
        except OSError:
            free[root] = None
    out["free_mb"] = free
    return out


# ── manifest / upload / delete ───────────────────────────────────────────────


@router.post("/compute/manifest")
async def manifest(request: Request) -> Dict[str, Any]:
    """What this node holds under each of ``roots`` (files and/or directories)."""
    body = await request.json()
    roots = body.get("roots") or []
    exclude = [str(s) for s in body.get("exclude_suffixes") or []]
    tops = [_inside(root) for root in roots]

    def walk_all() -> Dict[str, Any]:
        files: Dict[str, list] = {}
        links: Dict[str, str] = {}
        for top in tops:
            found = _walk(top, exclude)
            files.update(found["files"])
            links.update(found["links"])
        return {"files": files, "links": links}

    return await run_in_threadpool(walk_all)


@router.post("/compute/delete")
async def delete(request: Request) -> Dict[str, Any]:
    """Remove individual files/links (the mirror half of a sync)."""
    body = await request.json()
    removed = 0
    for path in body.get("paths") or []:
        norm = _inside(path)
        if os.path.islink(norm) or os.path.isfile(norm):
            os.unlink(norm)
            removed += 1
    return {"removed": removed}


def _extract(tar_path: Path) -> int:
    count = 0
    with tarfile.open(tar_path, "r:") as tar:
        members = []
        for member in tar.getmembers():
            path = "/" + member.name.lstrip("/")
            norm = _inside(path)
            if member.issym():
                _check_link(norm, member.linkname)
            elif member.islnk():
                raise HTTPException(status_code=400, detail=f"hard link refused: {member.name}")
            elif not (member.isfile() or member.isdir()):
                raise HTTPException(status_code=400, detail=f"special file refused: {member.name}")
            # Replace, never write through: a stale link at this name must not
            # redirect the new file somewhere else.
            if member.isfile() or member.issym():
                if os.path.islink(norm) or os.path.isfile(norm):
                    os.unlink(norm)
            member.name = norm.lstrip("/")
            members.append(member)
            count += 1
        tar.extractall("/", members=members, filter="tar")
    return count


@router.post("/compute/upload")
async def upload(request: Request) -> Dict[str, Any]:
    """Body is a plain (uncompressed) tar whose member names are absolute paths
    without the leading slash. Spooled to the work dir, validated, extracted."""
    settings.WORK_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="upload-", suffix=".tar", dir=settings.WORK_DIR)
    written = 0
    try:
        with os.fdopen(fd, "wb") as handle:
            async for chunk in request.stream():
                handle.write(chunk)
                written += len(chunk)
        count = await run_in_threadpool(_extract, Path(tmp))
    except tarfile.TarError as exc:
        raise HTTPException(status_code=400, detail=f"not a readable tar: {exc}")
    finally:
        Path(tmp).unlink(missing_ok=True)
    return {"extracted": count, "bytes": written}


# ── pulling results back ─────────────────────────────────────────────────────


@router.post("/compute/archive")
async def archive(request: Request):
    """A tar of the named files (and links), for Django to unpack at the same paths."""
    body = await request.json()
    paths = [_inside(p) for p in body.get("paths") or []]
    settings.WORK_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="pull-", suffix=".tar", dir=settings.WORK_DIR)
    os.close(fd)

    def pack() -> None:
        with tarfile.open(tmp, "w:", format=tarfile.PAX_FORMAT) as tar:
            for path in paths:
                if os.path.islink(path) or os.path.isfile(path):
                    tar.add(path, arcname=path.lstrip("/"), recursive=False)

    try:
        await run_in_threadpool(pack)
    except Exception:
        Path(tmp).unlink(missing_ok=True)
        raise
    return FileResponse(
        tmp, media_type="application/x-tar", filename="pull.tar",
        background=BackgroundTask(lambda: Path(tmp).unlink(missing_ok=True)),
    )


@router.post("/compute/release")
async def release(request: Request) -> Dict[str, Any]:
    """Delete a job's output directory once Django holds it. Nothing about a job
    stays on the node; only its inputs remain, as the cache."""
    body = await request.json()
    norm = _inside(body.get("path") or "")
    # A directory directly under a root (``/app/data/source``) is a whole category
    # of data, never one job's output.
    if os.path.dirname(norm) in ROOTS:
        raise HTTPException(status_code=400, detail=f"refusing to release top-level {norm}")
    existed = os.path.lexists(norm)
    if os.path.islink(norm) or os.path.isfile(norm):
        os.unlink(norm)
    elif os.path.isdir(norm):
        shutil.rmtree(norm)
    return {"removed": existed}


@router.post("/compute/clear")
async def clear() -> Dict[str, Any]:
    """Wipe the whole input cache. Refused while the trainer has a job."""
    if trainer_active():
        raise HTTPException(status_code=409, detail="a job is running on this node; not clearing")
    removed = 0
    for root in ROOTS:
        if not os.path.isdir(root):
            continue
        for name in os.listdir(root):
            full = os.path.join(root, name)
            if os.path.islink(full) or os.path.isfile(full):
                os.unlink(full)
            else:
                shutil.rmtree(full, ignore_errors=True)
            removed += 1
    log.info("compute cache cleared (%d top-level entries)", removed)
    return {"removed": removed}


# ── the trainer proxy ────────────────────────────────────────────────────────


@router.api_route("/fc/{path:path}", methods=["GET", "POST"])
async def proxy(path: str, request: Request):
    """Forward a job-lifecycle call to the trainer in this container."""
    if not path.startswith(_PROXY_PREFIXES):
        raise HTTPException(status_code=404, detail=f"/fc/{path} is not forwarded")
    if request.method == "POST" and path in _LAUNCHES:
        from . import builds

        if builds.stats().get("busy"):
            # One GPU: an engine compile and a training run would fight over it.
            raise HTTPException(status_code=409, detail="node busy: a TensorRT build is running")
        busy = await run_in_threadpool(ds_running)
        if busy:
            raise HTTPException(status_code=409, detail=f"node busy: DeepStream eval {busy} is running")
    body = await request.body()
    headers = {}
    if request.headers.get("content-type"):
        headers["content-type"] = request.headers["content-type"]
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.request(
                request.method, f"{TRAINER_URL}/{path}",
                params=dict(request.query_params), content=body, headers=headers,
            )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"trainer in this node unreachable: {exc}")
    return Response(
        content=resp.content, status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/json"),
    )


# ── the DeepStream runner ────────────────────────────────────────────────────

#: What ``/ds/*`` forwards: the eval lifecycle, engine builds for it, health.
_DS_PREFIXES = ("health", "video_evals", "models/build")


@router.api_route("/ds/{path:path}", methods=["GET", "POST"])
async def ds_proxy(path: str, request: Request):
    """Forward a DeepStream video-eval call to the runner beside this container,
    so Django drives a node's DeepStream with the API it drives its own ds-eval
    service with. One GPU: a DeepStream launch is refused (409, which Django
    waits out) while a trainer job or an engine compile holds it, and the
    trainer proxy refuses launches while a DeepStream eval runs."""
    if not DS_URL:
        raise HTTPException(status_code=404, detail="this node has no DeepStream runner installed")
    if not path.startswith(_DS_PREFIXES):
        raise HTTPException(status_code=404, detail=f"/ds/{path} is not forwarded")
    if request.method == "POST" and path in ("video_evals", "models/build"):
        from . import builds

        if builds.stats().get("busy"):
            raise HTTPException(status_code=409, detail="node busy: a TensorRT build is running")
        active = await run_in_threadpool(trainer_active)
        if active:
            raise HTTPException(status_code=409, detail=f"node busy: {active} trainer job(s) running")
    body = await request.body()
    headers = {}
    if request.headers.get("content-type"):
        headers["content-type"] = request.headers["content-type"]
    timeout = DS_BUILD_TIMEOUT if path == "models/build" else 120
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.request(
                request.method, f"{DS_URL}/{path}",
                params=dict(request.query_params), content=body, headers=headers,
            )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"DeepStream runner on this node unreachable: {exc}")
    return Response(
        content=resp.content, status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/json"),
    )


# ── the VLM backend ──────────────────────────────────────────────────────────


@router.post("/vlm/infer")
async def vlm_infer(request: Request):
    """One VLM call: multipart ``image`` (the frame's bytes) + ``payload`` (the
    backend's ``/infer`` body minus ``image_path``). The frame is uploaded with
    the call rather than synced, because a video eval's frames exist only as
    they are decoded; the weights are synced beforehand (``/compute/upload``)."""
    import uuid

    from . import builds

    if builds.stats().get("busy"):
        raise HTTPException(status_code=409, detail="node busy: a TensorRT build is running")
    form = await request.form()
    image = form.get("image")
    try:
        payload = json.loads(form.get("payload") or "{}")
    except ValueError:
        raise HTTPException(status_code=400, detail="payload is not JSON")
    if image is None or not hasattr(image, "read"):
        raise HTTPException(status_code=400, detail="missing image")
    os.makedirs(VLM_FRAMES, exist_ok=True)
    path = os.path.join(VLM_FRAMES, f"{uuid.uuid4().hex}.jpg")
    with open(path, "wb") as handle:
        handle.write(await image.read())
    try:
        async with httpx.AsyncClient(timeout=600) as client:
            resp = await client.post(f"{VLM_URL}/infer", json={**payload, "image_path": path})
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"VLM backend in this node unreachable: {exc}")
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return Response(content=resp.content, status_code=resp.status_code,
                    media_type=resp.headers.get("content-type", "application/json"))


@router.post("/vlm/unload")
async def vlm_unload():
    try:
        async with httpx.AsyncClient(timeout=180) as client:
            resp = await client.post(f"{VLM_URL}/unload")
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"VLM backend in this node unreachable: {exc}")
    return Response(content=resp.content, status_code=resp.status_code,
                    media_type=resp.headers.get("content-type", "application/json"))
