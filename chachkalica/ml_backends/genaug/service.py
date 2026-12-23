"""FastAPI service wrapping a generative image editor (FireRed-Image-Edit).

Same arrangement as ``ml_backends/vlm/service.py``: its own container and
torch/CUDA environment, one model warm at a time, a lock serializing
generation, and images passed as *paths* on the shared ``data/`` mount. The
Django worker says "edit this file with this prompt and write the result
there", and gets back timing and what ran.

Two things differ from the VLM backend, both because FireRed is ~14 GB of GPU
even at 4-bit:

* **It unloads itself when idle** (``GENAUG_IDLE_UNLOAD_S``, default 300 s),
  so a finished preview session hands the GPU back to training without anyone
  remembering to. The next request pays the reload. The editor lives in a
  child process (``worker.py``) and unloading ends that process, because a
  CUDA context is only ever freed by its process exiting — this one never
  initializes CUDA, so an idle service holds no GPU memory at all.
* **It refuses to load onto a busy GPU** and answers 503 with how much memory
  was free, instead of OOMing mid-load. Callers treat 503 as "try later".

Weights come from the offline HF cache (``HF_HOME`` + ``HF_HUB_OFFLINE=1``);
``manage.py fetch_genaug_weights`` lists what must be copied in.
"""

from __future__ import annotations

import ctypes
import logging
import multiprocessing
import os
import threading
import time

# Before torch initialises CUDA. Without it, unloading FireRed left 5.5 GiB
# reserved (a few small surviving tensors pin the text encoder's segments,
# which empty_cache() cannot release), so switching to another configuration
# — Lightning on/off, say — then refused to load for lack of free memory.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from fastapi import FastAPI, HTTPException
from PIL import Image, ImageOps
from pydantic import BaseModel

from ml_backends.genaug.editors.base import EditParams
from ml_backends.genaug.registry import required_repos
from ml_backends.genaug.worker import serve

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("genaug-backend")

app = FastAPI(title="Generative augmentation backend")

DATA_ROOT = os.environ.get("GENAUG_DATA_ROOT", "/app/data")
IDLE_UNLOAD_S = float(os.environ.get("GENAUG_IDLE_UNLOAD_S", "300"))
#: "model" (CPU offload: fits 16 GB of VRAM, but keeps ~25 GB of weights in host
#: RAM) or "none" (everything on the GPU: needs a 24 GB card, much less RAM).
DEFAULT_OFFLOAD = os.environ.get("GENAUG_OFFLOAD", "model")

_lock = threading.Lock()
_cache_key: tuple | None = None
_worker: tuple | None = None  # (Process, Connection)
_loaded: dict | None = None  # the warm editor's describe(), for /health
_last_used = 0.0
# spawn, not fork: a forked child would inherit whatever the parent imported,
# and CUDA cannot be used in a forked child anyway.
_mp = multiprocessing.get_context("spawn")


class EditRequest(BaseModel):
    image_path: str
    output_path: str
    prompt: str
    #: Extra images the prompt refers to as "Picture 2", "Picture 3", …
    reference_paths: list[str] = []
    seed: int = 42
    negative_prompt: str = " "
    num_inference_steps: int = 40
    true_cfg_scale: float = 4.0
    # Editor configuration — see registry.build_editor.
    editor: str = "firered"
    transformer: str = "q4_k_m"
    lightning: bool = False
    offload: str = DEFAULT_OFFLOAD


def _inside_data_root(path: str) -> bool:
    real = os.path.realpath(path)
    root = os.path.realpath(DATA_ROOT)
    return real == root or real.startswith(root + os.sep)


def _cache_miss(repo: str, filename: str | None) -> str | None:
    hub = os.path.join(os.environ.get("HF_HOME", ""), "hub")
    snapshot = os.path.join(hub, "models--" + repo.replace("/", "--"))
    if not os.path.isdir(snapshot):
        return (f"{repo} is not in the offline HF cache ({snapshot}) — see "
                f"`manage.py fetch_genaug_weights` for what to copy in")
    if filename:
        snapshots = os.path.join(snapshot, "snapshots")
        found = any(os.path.exists(os.path.join(snapshots, rev, filename))
                    for rev in (os.listdir(snapshots) if os.path.isdir(snapshots) else []))
        if not found:
            return (f"{repo} is cached but {filename} is not in it — see "
                    f"`manage.py fetch_genaug_weights`")
    return None


def _release() -> None:
    global _worker, _cache_key, _loaded
    if _worker is None:
        return
    proc, conn = _worker
    logger.info("unloading %s", (_loaded or {}).get("label", "editor worker"))
    try:
        conn.send(None)
    except (BrokenPipeError, OSError):
        pass
    proc.join(timeout=30)
    if proc.is_alive():
        proc.kill()
        proc.join()
    conn.close()
    _worker, _cache_key, _loaded = None, None, None


def _get_worker(req: EditRequest):
    global _worker, _cache_key
    key = (req.editor, req.transformer, req.lightning, req.offload)
    if _cache_key == key and _worker is not None and _worker[0].is_alive():
        return _worker
    _release()
    parent, child = _mp.Pipe()
    proc = _mp.Process(target=serve, daemon=True, args=(child, req.editor, {
        "transformer": req.transformer, "lightning": req.lightning, "offload": req.offload,
    }))
    proc.start()
    child.close()
    _worker, _cache_key = (proc, parent), key
    return _worker


def _idle_reaper() -> None:
    while True:
        time.sleep(15)
        if IDLE_UNLOAD_S <= 0 or _worker is None:
            continue
        if time.monotonic() - _last_used < IDLE_UNLOAD_S:
            continue
        # Non-blocking: an edit in progress means "not idle".
        if _lock.acquire(blocking=False):
            try:
                if _worker is not None and time.monotonic() - _last_used >= IDLE_UNLOAD_S:
                    _release()
            finally:
                _lock.release()


threading.Thread(target=_idle_reaper, daemon=True).start()


class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                ("used", ctypes.c_ulonglong)]


def _gpu() -> dict:
    # NVML, not torch.cuda: asking torch would create a CUDA context in this
    # process, and that context could never be given back.
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        return {"device": "cpu"}
    try:
        if nvml.nvmlInit_v2() != 0:
            return {"device": "unknown"}
        try:
            handle = ctypes.c_void_p()
            if nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) != 0:
                return {"device": "unknown"}
            name = ctypes.create_string_buffer(96)
            nvml.nvmlDeviceGetName(handle, name, 96)
            mem = _NvmlMemory()
            nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem))
        finally:
            nvml.nvmlShutdown()
        return {"device": name.value.decode(), "free_gib": round(mem.free / 2**30, 2),
                "total_gib": round(mem.total / 2**30, 2)}
    except Exception:  # noqa: BLE001 - health must answer even on a broken install
        return {"device": "unknown"}


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "gpu": _gpu(),
        "loaded": _loaded,
        "idle_unload_s": IDLE_UNLOAD_S,
        "hf_home": os.environ.get("HF_HOME"),
        "hf_offline": os.environ.get("HF_HUB_OFFLINE"),
    }


@app.post("/unload")
def unload() -> dict:
    with _lock:
        _release()
    return {"status": "ok"}


@app.post("/edit")
def edit(req: EditRequest) -> dict:
    global _last_used, _loaded
    for path in (req.image_path, req.output_path, *req.reference_paths):
        if not _inside_data_root(path):
            raise HTTPException(400, f"{path} is outside {DATA_ROOT}")
    for path in (req.image_path, *req.reference_paths):
        if not os.path.isfile(path):
            raise HTTPException(400, f"image not found at {path} — is data/ mounted here?")

    for repo, filename in required_repos(req.editor, req.transformer, req.lightning):
        miss = _cache_miss(repo, filename)
        if miss:
            raise HTTPException(400, miss)

    # Labels are relative to the displayed (EXIF-rotated) image — the
    # orientation the trainer reads too — so edit that one.
    image = ImageOps.exif_transpose(Image.open(req.image_path)).convert("RGB")
    references = [ImageOps.exif_transpose(Image.open(p)).convert("RGB")
                  for p in req.reference_paths]
    params = EditParams(
        negative_prompt=req.negative_prompt,
        num_inference_steps=req.num_inference_steps,
        true_cfg_scale=req.true_cfg_scale,
    )
    with _lock:
        try:
            proc, conn = _get_worker(req)
            try:
                conn.send((image, req.prompt, req.seed, params, references))
                reply = conn.recv()
            except (EOFError, BrokenPipeError, OSError) as exc:
                code = proc.exitcode
                _release()
                raise HTTPException(500, f"editor process died (exit code {code}) — "
                                         f"see the genaug-backend log") from exc
            if reply[0] != "ok":
                if not proc.is_alive() or reply[0] == "busy":
                    _release()  # it exits after a failed load; reap it
                status = {"busy": 503, "refused": 400}.get(reply[0], 500)
                raise HTTPException(status, reply[1])
            _, result, load_ms, edit_ms, _loaded = reply
        finally:
            _last_used = time.monotonic()

    os.makedirs(os.path.dirname(req.output_path), exist_ok=True)
    # Written to a temp name and renamed, so a reader never sees half a PNG.
    tmp = req.output_path + ".part"
    result.save(tmp, format="PNG")
    os.replace(tmp, req.output_path)
    logger.info("edited %s in %d ms (+%d ms load)", os.path.basename(req.image_path),
                edit_ms, load_ms if load_ms > 50 else 0)
    return {"output_path": req.output_path, "edit_ms": edit_ms, "load_ms": load_ms,
            "editor": _loaded}
