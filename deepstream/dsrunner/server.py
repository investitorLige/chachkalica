"""The ds-eval HTTP service. One eval at a time (one GPU); each runs as its own
``dsrunner.evaluate`` process, so a DeepStream crash takes the eval, not the
service.

    GET  /health                      {"status": "ok", "running": id|null, ...}
    POST /video_evals                 {id, output_dir, videos, model, stride, floor, tracker?}
                                      -> 202 started | 409 another eval is running
    GET  /video_evals/<id>            {status: running|ok|error|stopped|unknown,
                                       progress, returncode, log_tail}
    POST /video_evals/<id>/stop       SIGTERM: the current clip is closed valid
    POST /models/build                {onnx_path, name, max_batch?, precision?, force?}
                                      (synchronous; for building the Triton repo
                                       outside an eval)

Same shapes as a build node's video-eval endpoints, so Django follows both the
same way.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = int(os.environ.get("DS_EVAL_PORT", "8210"))
#: 0.0.0.0 inside compose (reached over the bridge network). A build node runs this
#: with host networking and binds loopback: it has no auth, and only the node
#: service in the next container (which checks the token) may call it.
HOST = os.environ.get("DS_EVAL_HOST", "0.0.0.0")
STOP_GRACE_S = 60
REPO = os.environ.get("DS_TRITON_REPO", "/app/data/triton/model_repository")
LOG_TAIL = 6000

_lock = threading.Lock()
_jobs: dict[str, dict] = {}  # id -> {proc, output_dir, log}


def _tail(path: Path) -> str:
    try:
        with path.open("rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - LOG_TAIL))
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


def _running() -> str | None:
    for job_id, job in _jobs.items():
        if job["proc"].poll() is None:
            return job_id
    return None


def _status(job_id: str) -> dict:
    job = _jobs.get(job_id)
    if job is None:
        return {"status": "unknown"}
    code = job["proc"].poll()
    try:
        progress = json.loads((Path(job["output_dir"]) / "progress.json").read_text())
    except (OSError, ValueError):
        progress = {}
    if code is None:
        state = "running"
    elif code == 0:
        state = "ok"
    else:
        state = "error"
    return {"status": state, "returncode": code, "progress": progress,
            "stopped": job.get("stopped", False), "log_tail": _tail(Path(job["log"]))}


def _start(body: dict) -> tuple[int, dict]:
    job_id = str(body.get("id") or "")
    if not re.fullmatch(r"[\w.-]+", job_id):
        return 400, {"error": "id must be a plain name"}
    for key in ("output_dir", "videos", "model", "stride", "floor"):
        if key not in body:
            return 400, {"error": f"missing {key}"}
    with _lock:
        busy = _running()
        if busy is not None:
            return 409, {"error": f"eval {busy} is running", "running": busy}
        out = Path(body["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / ".ds").mkdir(exist_ok=True)
        request_path = out / ".ds" / "request.json"
        request_path.write_text(json.dumps(body))
        log = out / ".ds" / "eval.log"
        (out / "progress.json").unlink(missing_ok=True)
        (out / ".ds" / "stop").unlink(missing_ok=True)
        fh = log.open("w")
        proc = subprocess.Popen([sys.executable, "-m", "dsrunner.evaluate", str(request_path)],
                                stdout=fh, stderr=subprocess.STDOUT, cwd="/app",
                                start_new_session=True)
        fh.close()
        _jobs[job_id] = {"proc": proc, "output_dir": str(out), "log": str(log)}
    return 202, {"status": "running", "id": job_id}


def _signal_group(proc, sig) -> None:
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def _stop(job_id: str) -> tuple[int, dict]:
    job = _jobs.get(job_id)
    if job is None:
        return 404, {"status": "unknown"}
    proc = job["proc"]
    if proc.poll() is None:
        job["stopped"] = True
        # The runner sits in GStreamer's C loop, where a Python signal handler
        # never runs: it watches for this file instead. SIGTERM for good
        # measure, SIGKILL if it still hasn't gone after the grace period.
        # The whole process group (its own session): the runner and its worker.
        (Path(job["output_dir"]) / ".ds" / "stop").touch()
        _signal_group(proc, signal.SIGTERM)

        def _kill():
            if proc.poll() is None:
                _signal_group(proc, signal.SIGKILL)

        timer = threading.Timer(STOP_GRACE_S, _kill)
        timer.daemon = True
        timer.start()
    return 200, _status(job_id)


def _fresh_modules():
    """``dsrunner.build`` and ``dsrunner.bundle`` as they are on disk now. The code
    is bind-mounted so a change needs no rebuild; evals already pick it up (each is
    a new process), but builds and bundles run in this long-lived one, which would
    otherwise keep whatever it imported first."""
    import importlib

    from dsrunner import build as ds_build
    from dsrunner import bundle as ds_bundle

    ds_build = importlib.reload(ds_build)
    return ds_build, importlib.reload(ds_bundle)


def _build(body: dict) -> tuple[int, dict]:
    """Build an engine in a child process (``python -m dsrunner.build``). TensorRT
    keeps what a build allocated for the life of the process, and this service
    lives for days: built in-process, every engine built since the last restart
    stayed resident (8.7 GB idle on 2026-12-14, next to a running eval)."""
    import tempfile

    try:
        cmd = [sys.executable, "-m", "dsrunner.build", str(body["onnx_path"]),
               str(body.get("repo") or REPO), str(body["name"]),
               "--precision", str(body.get("precision") or "auto"),
               "--max-batch", str(int(body.get("max_batch") or 8))]
    except KeyError as exc:
        return 400, {"error": f"missing {exc}"}
    if body.get("force"):
        cmd.append("--force")
    if body.get("expect"):
        cmd += ["--expect", json.dumps(body["expect"])]
    with tempfile.TemporaryDirectory() as tmp:
        result_path = Path(tmp) / "result.json"
        cmd += ["--result", str(result_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd="/app")
        try:
            result = json.loads(result_path.read_text())
        except (OSError, ValueError):
            result = None
    if isinstance(result, dict) and "build_error" in result:
        return 400, {"error": result["build_error"]}
    if proc.returncode != 0 or not isinstance(result, dict):
        tail = (proc.stdout + proc.stderr)[-3000:]
        return 500, {"error": f"build failed (exit {proc.returncode}): {tail}"}
    return 200, result


def _bundle(body: dict) -> tuple[int, dict]:
    """Package a model for the VMS team (see dsrunner/bundle.py)."""
    ds_build, ds_bundle = _fresh_modules()

    body = {"repo": REPO, **body}
    try:
        manifest = ds_bundle.build_bundle(body)
    except KeyError as exc:
        return 400, {"error": f"missing {exc}"}
    except (ds_build.BuildError, ds_bundle.BundleError) as exc:
        return 400, {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - report failures to the caller
        return 500, {"error": f"bundle failed: {exc}"}
    return 200, manifest


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, data: dict) -> None:
        raw = json.dumps(data, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return {}

    def do_GET(self):  # noqa: N802
        parts = [p for p in self.path.split("?")[0].split("/") if p]
        if parts == ["health"]:
            return self._send(200, {"status": "ok", "running": _running(), "repo": REPO,
                                    "deepstream": "9.1", "tensorrt": "10.16.0.72"})
        if len(parts) == 2 and parts[0] == "video_evals":
            return self._send(200, _status(parts[1]))
        return self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        parts = [p for p in self.path.split("?")[0].split("/") if p]
        if parts == ["video_evals"]:
            return self._send(*_start(self._body()))
        if len(parts) == 3 and parts[0] == "video_evals" and parts[2] == "stop":
            return self._send(*_stop(parts[1]))
        if parts == ["models", "build"]:
            return self._send(*_build(self._body()))
        if parts == ["bundles", "build"]:
            return self._send(*_bundle(self._body()))
        return self._send(404, {"error": "not found"})

    def log_message(self, fmt, *args):  # quieter: status polls every few seconds
        if not self.path.startswith("/video_evals/") and not self.path.startswith("/health"):
            super().log_message(fmt, *args)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[ds-eval] listening on {HOST}:{PORT}, Triton repo {REPO}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
