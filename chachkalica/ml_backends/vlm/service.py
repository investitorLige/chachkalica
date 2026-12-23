"""FastAPI service wrapping a vision-language model.

Runs in its own container with its own torch/CUDA environment, the same
arrangement ``friendy_chachkalica/service.py`` (the trainer) and the SAM backend
already use. The Django worker hands it a frame *path* on the shared ``data/``
mount and gets back a line of text.

**One model is warm at a time.** The cache holds exactly one entry and evicts on
any configuration change — the same trade-off the trainer's predict worker
makes, and for the same reason: these are multi-gigabyte models on a GPU already
shared with the trainer and the SAM backend. Alternating two VLM rows against
one video will reload on every call and be unusably slow; that is a deliberate
limit, not a bug.

**The model lives in a child process** (``worker.py``), and this process never
initializes CUDA. A CUDA context is only ever freed by its process exiting, so
``/unload`` — and the idle reaper (``VLM_IDLE_UNLOAD_S``, default 300 s), for
when nobody calls it — end that process, and an idle service holds no GPU
memory at all. The worker is single-threaded, so every CUDA call stays on one
thread, and ``_lock`` serializes callers so they queue rather than racing it.
``faulthandler`` is on in both processes so a native crash leaves a Python
traceback in the log.

Segfaults here under long Gemma 4 31B batches (Oct 2026) were *not* this
code: every one, and the other segfaults on the box that week, landed on
logical CPUs 4-7 -- the i9-14900K's two 6.0 GHz cores -- alongside machine
check errors and a kernel oops: a degrading CPU, not a software bug.

Weights come from the HF cache (``HF_HOME``), checked up front: anything not already
copied into ``data/hf_cache/hub`` cannot load here at all.
"""

from __future__ import annotations

import ctypes
import faulthandler
import logging
import multiprocessing
import os
import threading
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ml_backends.vlm.worker import serve

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vlm-backend")

app = FastAPI(title="VLM backend")

faulthandler.enable()

IDLE_UNLOAD_S = float(os.environ.get("VLM_IDLE_UNLOAD_S", "300"))

_lock = threading.Lock()
_cache_key: tuple | None = None
_worker: tuple | None = None  # (Process, Connection)
_loaded: str | None = None  # the warm adapter's label, for /health
_last_used = 0.0
# spawn, not fork: CUDA cannot be used in a forked child.
_mp = multiprocessing.get_context("spawn")


class InferRequest(BaseModel):
    image_path: str
    prompt: str
    backend: str = "transformers"
    family: str = ""
    weights: str = ""
    quantization: str = ""
    max_new_tokens: int = 128
    #: "text" for a free answer, "yesno" for a yes/no answer plus P(yes).
    mode: str = "text"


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


def _cache_miss(weights: str) -> str | None:
    """Why this repo cannot load, if the offline cache does not have it.

    transformers' own message for a cache miss is a generic "couldn't connect to
    huggingface.co", which hides the real
    cause. Checking first lets the error name the actual problem and the
    directory that has to appear.
    """
    if not weights or "/" not in weights or weights.startswith((".", "/", "~")):
        return None  # a local path — the loader's own error will be accurate
    hub = os.path.join(os.environ.get("HF_HOME", ""), "hub")
    if not os.path.isdir(hub):
        return f"the HF cache at {hub} does not exist"
    snapshot = os.path.join(hub, "models--" + weights.replace("/", "--"))
    if not os.path.isdir(snapshot):
        return (
            f"{weights} is not in the offline HF cache — huggingface.co is not "
            f"reachable from here, so its snapshot has to be copied to {snapshot} "
            f"first (see `manage.py fetch_vlm_weights`)"
        )
    return None


def _release() -> str | None:
    """End the worker process, freeing its model and CUDA context. Hold ``_lock``."""
    global _worker, _cache_key, _loaded
    if _worker is None:
        return None
    proc, conn = _worker
    label = _loaded
    logger.info("unloading %s", label or "VLM worker")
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
    return label


def _get_worker(req: InferRequest):
    """Return the worker for this configuration, replacing any other. Hold ``_lock``."""
    global _worker, _cache_key
    key = (req.backend, req.family, req.weights, req.quantization)
    if _cache_key == key and _worker is not None and _worker[0].is_alive():
        return _worker
    if _worker is not None:
        logger.info("evicting %s to make room for %s", _cache_key, key)
    _release()
    parent, child = _mp.Pipe()
    proc = _mp.Process(target=serve, daemon=True, args=(child, *key))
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
        # Non-blocking: an inference in progress means "not idle".
        if _lock.acquire(blocking=False):
            try:
                if _worker is not None and time.monotonic() - _last_used >= IDLE_UNLOAD_S:
                    _release()
            finally:
                _lock.release()


threading.Thread(target=_idle_reaper, daemon=True).start()


@app.get("/health")
def health() -> dict:
    gpu = _gpu()
    return {
        "status": "ok",
        "device": gpu.get("device"),
        "gpu": gpu,
        "loaded": _loaded,
        "idle_unload_s": IDLE_UNLOAD_S,
        "hf_home": os.environ.get("HF_HOME"),
        "hf_offline": os.environ.get("HF_HUB_OFFLINE"),
    }


@app.post("/unload")
def unload() -> dict:
    """Drop the warm model and hand all of its GPU memory back.

    Called by the worker when a batch of VLM work finishes and nothing else is
    queued: the GPU is shared with the trainer and the SAM backend, and a 31B
    model left warm holds most of it for nobody. Ending the worker process is
    what also frees the CUDA context.
    """
    with _lock:
        label = _release()
    if label:
        logger.info("unloaded %s", label)
    return {"unloaded": label}


@app.post("/infer")
def infer(req: InferRequest) -> dict:
    global _last_used, _loaded
    if not os.path.isfile(req.image_path):
        # The caller and this service share the data/ mount, so a missing file
        # here almost always means the mount is wrong rather than the frame is.
        raise HTTPException(
            status_code=400,
            detail=f"frame not found at {req.image_path} — is data/ mounted here?",
        )

    if req.backend == "transformers":
        miss = _cache_miss(req.weights)
        if miss:
            raise HTTPException(status_code=400, detail=miss)

    started = time.monotonic()
    with _lock:
        try:
            proc, conn = _get_worker(req)
            try:
                conn.send((req.image_path, req.prompt, req.max_new_tokens, req.mode))
                reply = conn.recv()
            except (EOFError, BrokenPipeError, OSError) as exc:
                code = proc.exitcode if not proc.is_alive() else None
                _release()
                logger.error("VLM worker died (exit code %s)", code)
                raise HTTPException(
                    status_code=500,
                    detail=f"VLM worker process died (exit code {code}) — see the vlm-backend log",
                ) from exc
            if reply[0] != "ok":
                if not proc.is_alive() or _loaded is None:
                    _release()  # it exits after a failed load; reap it
                status = 501 if reply[0] == "unsupported" else 500
                raise HTTPException(status_code=status, detail=reply[1])
            _, text, _load_ms, _loaded, score = reply
        finally:
            _last_used = time.monotonic()

    return {"text": text, "score": score,
            "latency_ms": int((time.monotonic() - started) * 1000)}
