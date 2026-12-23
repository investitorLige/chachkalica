"""The child process that owns the editor — and with it, every byte of CUDA.

A CUDA context, once a process creates one, stays until that process exits:
``torch.cuda.empty_cache()`` hands back the allocator's blocks but never the
~250 MB context itself. So the service process never touches CUDA, and this
process does all of it. "Unload" is then simply "let this process exit", which
returns the GPU to exactly nothing.

One worker serves one editor configuration (``service._cache_key``); a request
for a different one replaces the worker rather than swapping models inside it.

Protocol over the pipe, one message each way per edit:

* in:  ``(image, prompt, seed, params, references)``, or ``None`` to exit
* out: ``("ok", result_image, load_ms, edit_ms, describe)``,
  ``("busy", message)`` (not enough free VRAM to load — the worker then exits),
  ``("refused", message)`` (the request is wrong for this editor, e.g.
  reference images it cannot take), or ``("error", message)``
"""

from __future__ import annotations

import logging
import time


def serve(conn, editor_name: str, config: dict) -> None:
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("genaug-backend")

    from ml_backends.genaug.editors.firered import GpuBusyError
    from ml_backends.genaug.registry import build_editor

    editor = None
    while True:
        try:
            msg = conn.recv()
        except EOFError:  # the service went away
            return
        if msg is None:
            return
        image, prompt, seed, params, references = msg
        started = time.monotonic()
        if editor is None:
            try:
                candidate = build_editor(editor_name, config)
                logger.info("loading %s", candidate.label)
                candidate.load()
                editor = candidate
            except GpuBusyError as exc:
                # Checking free memory already created a context here; exiting
                # is what gives it back.
                conn.send(("busy", str(exc)))
                return
            except Exception as exc:  # noqa: BLE001
                logger.exception("load failed")
                conn.send(("error", f"{type(exc).__name__}: {exc}"))
                return
        load_ms = int((time.monotonic() - started) * 1000)
        if references and not editor.supports_references:
            conn.send(("refused", f"{editor.label} cannot take reference images"))
            continue
        try:
            edit_started = time.monotonic()
            result = editor.edit(image, prompt, seed, params, references=references)
            edit_ms = int((time.monotonic() - edit_started) * 1000)
        except Exception as exc:  # noqa: BLE001
            logger.exception("edit failed")
            conn.send(("error", f"{type(exc).__name__}: {exc}"))
            continue
        conn.send(("ok", result, load_ms, edit_ms, editor.describe()))
