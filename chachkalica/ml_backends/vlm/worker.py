"""The child process that owns the VLM — and with it, every byte of CUDA.

A CUDA context, once a process creates one, stays until that process exits:
``torch.cuda.empty_cache()`` hands back the allocator's blocks but never the
context itself (~490 MB on the 4090). So the service process never touches
CUDA, and this process does all of it. "Unload" is then simply "let this
process exit", which returns the GPU to exactly nothing — the same arrangement
as ``ml_backends/genaug/worker.py``.

One worker serves one model configuration (``service._cache_key``); a request
for a different one replaces the worker rather than swapping models inside it.
Being single-threaded, it also keeps every CUDA call on one thread, which the
old in-process ``_gpu`` executor existed to guarantee.

Protocol over the pipe, one message each way per inference:

* in:  ``(image_path, prompt, max_new_tokens, mode)``, or ``None`` to exit.
  ``mode`` is ``"text"`` (a free answer) or ``"yesno"`` (a yes/no answer
  scored by P(yes) from the logits — see ``VlmAdapter.score_yes_no``).
* out: ``("ok", text, load_ms, label, score)`` (``score`` None in text mode), ``("unsupported", message)`` (the
  adapter raised NotImplementedError), or ``("error", message)``. A failed
  load sends ``("error", ...)`` and exits, so its context goes with it.
"""

from __future__ import annotations

import faulthandler
import logging
import time


def serve(conn, backend: str, family: str, weights: str, quantization: str) -> None:
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("vlm-backend")
    faulthandler.enable()

    from ml_backends.vlm.registry import build_adapter

    adapter = None
    while True:
        try:
            msg = conn.recv()
        except EOFError:  # the service went away
            return
        if msg is None:
            return
        image_path, prompt, max_new_tokens, *rest = msg
        mode = rest[0] if rest else "text"
        started = time.monotonic()
        if adapter is None:
            try:
                candidate = build_adapter(backend, family, weights, quantization)
                logger.info("loading %s", candidate.label)
                candidate.load()
                adapter = candidate
                logger.info("loaded %s", adapter.label)
            except NotImplementedError as exc:
                conn.send(("unsupported", str(exc)))
                return
            except Exception as exc:  # noqa: BLE001
                logger.exception("load failed")
                conn.send(("error", f"{type(exc).__name__}: {exc}"))
                return
        load_ms = int((time.monotonic() - started) * 1000)
        try:
            if mode == "yesno":
                text, score = adapter.score_yes_no(image_path, prompt)
            else:
                text, score = adapter.infer(image_path, prompt, max_new_tokens), None
        except NotImplementedError as exc:
            conn.send(("unsupported", str(exc)))
            continue
        except Exception as exc:  # noqa: BLE001
            logger.exception("inference failed")
            conn.send(("error", f"{type(exc).__name__}: {exc}"))
            continue
        conn.send(("ok", text, load_ms, adapter.label, score))
