"""DeepStream/Triton engines on this node's GPU (build kind ``triton_engine``).

The VMS team's DeepStream 9.1 / Triton 2.67 loads only engines built by
TensorRT **10.16.0.72** on the same GPU architecture. This node's main Python
carries whatever TensorRT the trainer image pins (TensorRT bundles, training),
so DeepStream engines are built by an interpreter that has exactly DeepStream's
TensorRT: this process's own Python when its TensorRT already is that version,
otherwise ``/opt/trt-ds/venv`` — a venv on top of the trainer's packages that
swaps in just TensorRT, pinned from ``deepstream/requirements.txt`` (the same
file as the Django box's ``ds-eval`` service). ``Dockerfile.full`` decides which
at image build and fails the build if neither has the pin.

The build itself is ``deepstream/dsrunner/build.py`` — byte-for-byte the step the
Django box's DeepStream video evals and bundle exports run — in a subprocess on
that interpreter. It returns the Triton model directory (``config.pbtxt``,
``1/model.plan``, ``ds_meta.json``, ``source/``) as the build's artifact; the
Django box assembles the bundle around it (parser library, configs, README).

Spec (``POST /builds`` with ``kind: "triton_engine"``)::

    {"kind": "triton_engine", "name": "<engine name>", "precision": "auto",
     "max_batch": 8, "require_tensorrt": "10.16.0.72"}

plus the usual ``model`` / ``model_meta`` uploads (the trainer's
``/export_trt_onnx`` graph and its Contract-B meta).

``kind: "triton_bundle"`` (same spec plus a ``bundle`` block) goes one step
further and assembles the whole VMS bundle here too — ``dsrunner/bundle.py``:
parser library, nvinferserver/tracker/deepstream-app configs, README, MANIFEST.
That needs DeepStream's headers to compile the parser, so only a node on the
DeepStream image can (the engine node, ``Dockerfile.engines``); ``/health``
says so in ``triton.bundle``. Its artifact carries both the engine directory
(for the caller's engine store) and the bundle tarball::

    engine/<name>/{config.pbtxt, 1/model.plan, ds_meta.json, source/}
    bundle/<stem>.tar.gz
    manifest.json        the bundle's MANIFEST (minus per-file hashes) + engine_meta

    "bundle": {"stem": "weapon_detector-triton-20261215-1200", "model_name": "...",
               "interval": 0, "threshold": 0.3, "title": "...", "source": {...},
               "tracker_yaml": null}
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional

KIND = "triton_engine"
KIND_BUNDLE = "triton_bundle"
KINDS = (KIND, KIND_BUNDLE)
#: What DeepStream 9.1 / Triton 2.67 ship. Django sends it as ``require_tensorrt``;
#: a node whose DeepStream interpreter differs refuses rather than build an
#: engine the VMS side cannot load.
DEEPSTREAM_TENSORRT = "10.16.0.72"
_NAME = re.compile(r"^[A-Za-z0-9_-]{1,96}$")
_VALID_PRECISION = ("auto", "fp16", "fp32")
_STEM = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,159}$")
APP_ROOT = Path(os.environ.get("BUILDNODE_APP_ROOT", "/app"))
#: DeepStream's SDK: its headers are what the bundle's parser library compiles against.
DS_ROOT = Path(os.environ.get("BUILDNODE_DS_ROOT", "/opt/nvidia/deepstream/deepstream"))
#: Compiled parser libraries, keyed by source hash (dsrunner.bundle.compile_parser).
#: Kept across builds: a build's own scratch would recompile it every time.
PARSER_CACHE = Path(os.environ.get("BUILDNODE_PARSER_CACHE", "/var/lib/buildnode/parsers"))

_describe_lock = threading.Lock()
_described: Optional[Dict[str, Any]] = None


class TritonSpecError(ValueError):
    pass


def python() -> str:
    """The interpreter with DeepStream's TensorRT."""
    explicit = os.environ.get("BUILDNODE_TRITON_PYTHON")
    if explicit:
        return explicit
    venv = Path("/opt/trt-ds/venv/bin/python")
    return str(venv) if venv.exists() else sys.executable


def _env() -> Dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(APP_ROOT / "deepstream"), str(APP_ROOT / "friendy_chachkalica")])
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _probe() -> Dict[str, Any]:
    info: Dict[str, Any] = {"available": False, "tensorrt_version": None,
                            "python": python(), "error": None,
                            "required_tensorrt": DEEPSTREAM_TENSORRT}
    if not (APP_ROOT / "deepstream" / "dsrunner" / "build.py").is_file():
        info["error"] = "dsrunner is not in this image"
        return info
    try:
        out = subprocess.run(
            [info["python"], "-c",
             "import tensorrt, onnx, dsrunner.build; print(tensorrt.__version__)"],
            capture_output=True, text=True, timeout=180, env=_env())
        if out.returncode == 0:
            info["tensorrt_version"] = out.stdout.strip().splitlines()[-1]
            info["available"] = info["tensorrt_version"] == DEEPSTREAM_TENSORRT
            if not info["available"]:
                info["error"] = (f"TensorRT {info['tensorrt_version']}, DeepStream 9.1 "
                                 f"needs {DEEPSTREAM_TENSORRT}")
        else:
            lines = (out.stderr or out.stdout).strip().splitlines()
            info["error"] = (lines[-1] if lines else f"exit {out.returncode}")[:300]
    except Exception as exc:  # noqa: BLE001 - reportable, never fatal
        info["error"] = f"{type(exc).__name__}: {exc}"[:300]
    _check_driver(info)
    info["bundle"], info["bundle_error"] = _bundle_capability(info)
    return info


#: TensorRT 10.16's CUDA 13 runtime (DeepStream 9.1) needs a CUDA 13 driver. On
#: an older one the import still works and only the build fails (CUDA error 35,
#: "insufficient driver"), so the probe has to look at the driver itself.
MIN_DRIVER_MAJOR = 580


def _check_driver(info: Dict[str, Any]) -> None:
    if not info.get("available"):
        return
    try:
        from . import gpu
        driver = gpu.describe().get("driver_version")
    except Exception:  # noqa: BLE001 - no NVML: leave the verdict to the build
        return
    info["driver_version"] = driver
    try:
        major = int(str(driver).split(".")[0])
    except (TypeError, ValueError):
        return
    if major < MIN_DRIVER_MAJOR:
        info["available"] = False
        info["error"] = (f"NVIDIA driver {driver} is too old for DeepStream 9.1 / TensorRT "
                         f"{DEEPSTREAM_TENSORRT} (CUDA 13): needs {MIN_DRIVER_MAJOR} or newer")


def _bundle_capability(info: Dict[str, Any]):
    """Whether this node can assemble a whole VMS bundle (kind ``triton_bundle``):
    it can build the engine, and it has DeepStream's headers and a compiler for
    the parser library. Only the DeepStream-based engine node does."""
    if not info.get("available"):
        return False, "cannot build DeepStream engines"
    if not (DS_ROOT / "sources" / "includes" / "nvdsinferserver").is_dir():
        return False, f"no DeepStream SDK headers under {DS_ROOT} (not the DeepStream image)"
    if not shutil.which("make") or not (shutil.which("g++") or shutil.which("c++")):
        return False, "no make/g++ to compile the parser library"
    return True, None


_probing: Optional[threading.Thread] = None


def describe(*, block: bool = False) -> Dict[str, Any]:
    """``{"available", "tensorrt_version", "python", "error", ...}`` for
    ``/health``. Probed once per process, in the background (a subprocess import
    of TensorRT takes seconds; ``/health`` must answer in a few): until the probe
    finishes this reports ``probing: true``. ``block`` waits for it."""
    global _described, _probing

    def work():
        global _described
        result = _probe()
        with _describe_lock:
            _described = result

    with _describe_lock:
        if _described is not None:
            return _described
        if _probing is None:
            _probing = threading.Thread(target=work, daemon=True, name="triton-probe")
            _probing.start()
        thread = _probing
    if block:
        thread.join()
        return _described or _probe()
    return {"available": False, "probing": True, "python": python(),
            "required_tensorrt": DEEPSTREAM_TENSORRT}


def parse_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    name = str(spec.get("name") or "")
    if not _NAME.match(name):
        raise TritonSpecError(f"name must be letters, digits, _ or - (≤96), got {name!r}")
    precision = str(spec.get("precision") or "auto")
    if precision not in _VALID_PRECISION:
        raise TritonSpecError(f"precision must be one of {_VALID_PRECISION}, got {precision!r}")
    try:
        raw = spec.get("max_batch")
        max_batch = 8 if raw is None else int(raw)
    except (TypeError, ValueError):
        raise TritonSpecError("max_batch must be an integer") from None
    if not 1 <= max_batch <= 64:
        raise TritonSpecError("max_batch must be 1..64")
    required = str(spec.get("require_tensorrt") or DEEPSTREAM_TENSORRT)
    kind = str(spec.get("kind") or KIND)
    if kind not in KINDS:
        raise TritonSpecError(f"kind must be one of {KINDS}, got {kind!r}")
    parsed = {"kind": kind, "name": name, "precision": precision, "max_batch": max_batch,
              "require_tensorrt": required, "model_file": "model.onnx"}
    if kind == KIND_BUNDLE:
        parsed["bundle"] = _parse_bundle(spec.get("bundle"), name)
    return parsed


def _parse_bundle(raw: Any, engine_name: str) -> Dict[str, Any]:
    """The bundle options of a ``triton_bundle`` spec, checked field by field:
    they end up in file names and config files on this node."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise TritonSpecError("bundle must be a mapping")
    stem = str(raw.get("stem") or f"{engine_name}-triton")
    if not _STEM.match(stem):
        raise TritonSpecError(f"bundle.stem must be letters, digits, _ . or - (≤160), got {stem!r}")
    model_name = str(raw.get("model_name") or engine_name)
    if not 0 < len(model_name) <= 128:
        raise TritonSpecError("bundle.model_name must be 1..128 characters")
    try:
        interval = int(raw.get("interval") or 0)
    except (TypeError, ValueError):
        raise TritonSpecError("bundle.interval must be an integer") from None
    if not 0 <= interval <= 1000:
        raise TritonSpecError("bundle.interval must be 0..1000")
    threshold = raw.get("threshold", 0.3)
    try:
        if isinstance(threshold, dict):
            threshold = {str(k): float(v) for k, v in threshold.items()}
            bad = [v for v in threshold.values() if not 0.0 <= v <= 1.0]
        else:
            threshold = float(threshold)
            bad = [] if 0.0 <= threshold <= 1.0 else [threshold]
    except (TypeError, ValueError):
        raise TritonSpecError("bundle.threshold must be a number or a {class: number} map") from None
    if bad:
        raise TritonSpecError(f"bundle.threshold values must be 0..1, got {bad}")
    tracker = raw.get("tracker_yaml")
    if tracker is not None and (not isinstance(tracker, str) or len(tracker) > 64 * 1024):
        raise TritonSpecError("bundle.tracker_yaml must be text, ≤64 KB")
    source = raw.get("source")
    source = {} if source is None else source
    if not isinstance(source, dict) or len(json.dumps(source, default=str)) > 256 * 1024:
        raise TritonSpecError("bundle.source must be a mapping, ≤256 KB as JSON")
    return {"stem": stem, "model_name": model_name, "interval": interval,
            "threshold": threshold, "title": str(raw.get("title") or stem)[:200],
            "source": source, "tracker_yaml": tracker}


def check_available(required: str, *, bundle: bool = False) -> None:
    info = describe(block=True)
    if not info.get("tensorrt_version") or info["tensorrt_version"] != required:
        raise TritonSpecError(
            f"this node cannot build DeepStream engines with TensorRT {required}: "
            f"{info.get('error') or 'its DeepStream TensorRT is ' + str(info.get('tensorrt_version'))}")
    if bundle and not info.get("bundle"):
        raise TritonSpecError(
            "this node builds DeepStream engines but cannot assemble the VMS bundle: "
            f"{info.get('bundle_error') or 'not supported'} — send kind triton_engine and "
            "bundle it where DeepStream is installed")


def _stream(record, cmd, *, label: str, prefixes) -> None:
    """Run ``cmd`` on the DeepStream interpreter, keeping the lines that matter in
    the build log; raise with the output's tail if it fails."""
    log = record.append
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env=_env(), cwd=str(APP_ROOT))
    output = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\n")
        output.append(line)
        if line.startswith(prefixes) or "rror" in line:
            log(line[:500])
    proc.stdout.close()
    if proc.wait() != 0:
        tail = "\n".join(output[-15:])
        raise RuntimeError(f"{label} exited {proc.returncode}:\n{tail}")


def _build_engine(record, spec: Dict[str, Any]):
    """Build the engine into the scratch model repository. Returns (repo, meta)."""
    inputs = record.scratch / "inputs"
    repo = record.scratch / "work" / "model_repository"
    repo.mkdir(parents=True, exist_ok=True)
    onnx = inputs / spec["model_file"]
    if not onnx.is_file() or not (inputs / "model.meta.json").is_file():
        raise TritonSpecError("model.onnx and model.meta.json must both be uploaded")

    cmd = [python(), "-m", "dsrunner.build", str(onnx), str(repo), spec["name"],
           "--precision", spec["precision"], "--max-batch", str(spec["max_batch"])]
    record.append(f"[triton] {' '.join(cmd[1:])}")
    _stream(record, cmd, label="dsrunner.build", prefixes=("[build]", "[trt]", "[autocast]"))

    meta = json.loads((repo / spec["name"] / "ds_meta.json").read_text())
    trt_version = (meta.get("provenance") or {}).get("tensorrt_version")
    if trt_version != spec["require_tensorrt"]:
        raise RuntimeError(f"built with TensorRT {trt_version}, asked for {spec['require_tensorrt']}")
    return repo, meta


#: Runs dsrunner.bundle.build_bundle on the DeepStream interpreter and writes its
#: manifest (minus per-file hashes, which are inside the bundle) to argv[2].
_BUNDLE_SCRIPT = (
    "import json, sys\n"
    "from dsrunner.bundle import build_bundle\n"
    "m = build_bundle(json.load(open(sys.argv[1])))\n"
    "m.pop('files', None)\n"
    "json.dump(m, open(sys.argv[2], 'w'), default=str)\n"
)


def _build_bundle(record, spec: Dict[str, Any], repo: Path) -> Dict[str, Any]:
    """Assemble the VMS bundle around the engine just built. Returns its manifest."""
    opts = spec["bundle"]
    work = record.scratch / "work"
    # compile_parser caches under <repo>/../parsers; point that at the node's cache.
    try:
        PARSER_CACHE.mkdir(parents=True, exist_ok=True)
        parsers = work / "parsers"
        if not parsers.exists():
            parsers.symlink_to(PARSER_CACHE, target_is_directory=True)
    except OSError as exc:  # a read-only cache only costs a recompile
        record.append(f"[triton] parser cache unavailable ({exc}); compiling into scratch")
    out = work / "bundle" / f"{opts['stem']}.tar.gz"
    request = {
        "engine_name": spec["name"], "repo": str(repo), "use_existing": True,
        "model_name": opts["model_name"], "max_batch": spec["max_batch"],
        "interval": opts["interval"], "threshold": opts["threshold"],
        "output_path": str(out), "title": opts["title"], "source": opts["source"],
        "tracker_yaml": opts["tracker_yaml"],
    }
    req_file, manifest_file = work / "bundle_request.json", work / "bundle_manifest.json"
    req_file.write_text(json.dumps(request, default=str))
    record.append(f"[triton] assembling bundle {out.name}")
    _stream(record, [python(), "-c", _BUNDLE_SCRIPT, str(req_file), str(manifest_file)],
            label="dsrunner.bundle", prefixes=("[bundle]",))
    manifest = json.loads(manifest_file.read_text())
    if not out.is_file():
        raise RuntimeError(f"bundle step finished but wrote no {out.name}")
    return manifest


def run(record, spec: Dict[str, Any], *, gpu_identity: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    """Build the engine (and for ``triton_bundle`` the whole VMS bundle) in the
    record's scratch dir and pack the artifact. Returns the build's result dict."""
    repo, meta = _build_engine(record, spec)
    model_dir = repo / spec["name"]
    manifest = None
    if spec["kind"] == KIND_BUNDLE:
        manifest = _build_bundle(record, spec, repo)

    with tarfile.open(record.artifact, "w:gz") as tar:
        if manifest is None:
            tar.add(model_dir, arcname=spec["name"])
        else:
            tar.add(model_dir, arcname=f"engine/{spec['name']}")
            bundle = Path(manifest["bundle_path"])
            tar.add(bundle, arcname=f"bundle/{bundle.name}")
            data = json.dumps(manifest, indent=2, default=str).encode()
            info = tarfile.TarInfo("manifest.json")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    identity = gpu_identity()
    record.append(f"[triton] done — {meta.get('precision')} engine, batch ≤ {meta.get('max_batch')}"
                  f"{', VMS bundle' if manifest else ''}, {record.artifact.stat().st_size} bytes")
    result = {
        "kind": spec["kind"],
        "engine_name": spec["name"],
        "artifact_bytes": record.artifact.stat().st_size,
        "precision": meta.get("precision"),
        "max_batch": meta.get("max_batch"),
        "tensorrt_version": (meta.get("provenance") or {}).get("tensorrt_version"),
        "gpu_name": identity.get("gpu_name"),
        "compute_capability": identity.get("compute_capability"),
        "driver_version": identity.get("driver_version"),
        "built_s": meta.get("built_s"),
    }
    if manifest is not None:
        result["bundle_name"] = Path(manifest["bundle_path"]).name
        result["bundle_bytes"] = manifest.get("bundle_bytes")
    return result
