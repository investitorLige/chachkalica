"""Compile a model's ONNX into a Triton model that DeepStream serves.

Input: the trainer's TensorRT-ready ONNX and its ``.meta.json`` (Contract B:
``/export_trt_onnx``). Output, under the Triton model repository::

    <repo>/<name>/config.pbtxt          tensorrt_plan, max_batch_size
    <repo>/<name>/1/model.plan          TensorRT 10.16 engine
    <repo>/<name>/ds_meta.json          classes, input size, provenance
    <repo>/<name>/source/model.ds.onnx  the graph the plan was built from

The model takes what DeepStream hands it with no further arithmetic: RGB, 0–255
float, ``[B, 3, S, S]`` — the frame stretched to the square input (the service's
``resize_mode: square``). The meta's scaling and per-channel mean/std are baked
into the graph as a Mul + Add at its input, because nvinferserver can only apply
one scale factor to all three channels and ImageNet's std differs per channel.
Doing it in the graph also gives the VMS team a model with the simplest possible
input contract.

Engines are built with the repo's own ``ml/trt_export`` builder (the trainer's),
so precision follows the same per-arch rules: fp16 for rtdetr, AutoCast fp16
for dfine (ModelOpt is installed here), and the same fp32 keep-lists.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

#: Bumped when the built artifact changes shape, so an older build is redone.
BUILD_VERSION = 1

#: Input tensor name of every model built here.
INPUT_NAME = "input_rgb255"
#: Second input of letterboxed models: [B, 2] rows, columns of real picture.
VALID_INPUT = "valid_hw"


class BuildError(RuntimeError):
    pass


def letterbox_content(frame_w: int, frame_h: int, size: int) -> tuple[int, int]:
    """``(width, height)`` of the picture inside nvinferserver's ``size × size``
    letterbox for a ``frame_w × frame_h`` frame — its own arithmetic
    (libs/nvdsinferserver/infer_preprocess.cpp, DS 9.1), mirrored by the custom
    processor in ``parser/nvdsinferserver_chachka_process.cpp``."""
    src_w, src_h = int(frame_w) & ~1, int(frame_h) & ~1
    w = h = int(size)
    if src_w > 0 and src_h > 0:
        hdest = size * src_h / src_w
        if hdest <= size:
            h = int(hdest)
        else:
            w = int(size * src_w / src_h)
    return w & ~1, h & ~1


def _meta_of(onnx_path: Path) -> dict:
    meta_path = onnx_path.with_suffix(".meta.json")
    if not meta_path.is_file():
        raise BuildError(f"meta sidecar not found next to the ONNX: {meta_path}")
    return json.loads(meta_path.read_text())


def check_meta(meta: dict) -> dict:
    """How DeepStream must feed this model, or :class:`BuildError` for one it
    cannot feed the way the trainer does::

        {"size": S, "mode": "square" | "letterbox", "layout": "rgb" | "bgr",
         "pad": [r, g, b] in the model's input units (letterbox only),
         "box_coords": "input_normalized" | "input_pixels"}
    """
    inp = meta.get("input") or {}
    mode = inp.get("resize_mode")
    if mode not in ("square", "letterbox") or not inp.get("size"):
        raise BuildError(
            f"input resize_mode {mode!r}: only 'square' (stretch to a square input) and "
            f"'letterbox' (fit, pad bottom-right to a square) run on DeepStream.")
    if mode == "letterbox" and int(inp.get("multiple") or 0) not in (0, int(inp["size"])):
        raise BuildError(f"letterbox with multiple={inp.get('multiple')}: only an exact "
                         f"square canvas runs on DeepStream.")
    coords = meta.get("box_coords")
    if coords not in ("input_normalized", "input_pixels"):
        raise BuildError(f"box_coords {coords!r}: only 'input_normalized' and 'input_pixels' "
                         f"outputs are parsed on DeepStream.")
    layout = (meta.get("layout") or "rgb").lower()
    if layout not in ("rgb", "bgr"):
        raise BuildError(f"layout {meta.get('layout')!r}: only RGB/BGR models are supported.")
    pad = inp.get("pad_value", 0.0)
    pad = [float(pad)] * 3 if isinstance(pad, (int, float)) else [float(v) for v in pad]
    if len(pad) != 3:
        raise BuildError(f"pad_value {inp.get('pad_value')!r}: need one value or three.")
    return {"size": int(inp["size"]), "mode": mode, "layout": layout, "pad": pad,
            "box_coords": coords}


def bake_input(src: Path, dst: Path, meta: dict, spec: dict) -> str:
    """Write ``src`` with an RGB 0–255 input named :data:`INPUT_NAME`, fixed to
    ``S × S``, scaled and normalized inside the graph. Returns the original
    input's name.

    Letterboxed models (``spec["mode"] == "letterbox"``) also get
    :data:`VALID_INPUT` ``[B, 2]`` — rows and columns of real picture in the
    input, filled per frame by the custom processor in ``libnvds_chachka.so`` —
    and the graph then

    * repaints everything outside that rectangle with the model's own pad
      colour (DeepStream pads black, the model was trained on its pad colour);
    * divides ``input_pixels`` boxes by S and clips them to the picture, so the
      ``boxes`` output is normalized to the input like every other model's.
      DeepStream undoes its own letterbox scaling when it attaches the objects.
    """
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    size = spec["size"]
    letterbox = spec["mode"] == "letterbox"
    model = onnx.load(str(src))
    graph = model.graph
    initializers = {i.name for i in graph.initializer}
    inputs = [i for i in graph.input if i.name not in initializers]
    if len(inputs) != 1:
        raise BuildError(f"expected one graph input, found {[i.name for i in inputs]}")
    original = inputs[0]
    if original.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise BuildError("the graph input must be float32")
    out_names = [o.name for o in graph.output]
    if (letterbox or spec["box_coords"] != "input_normalized") and "boxes" not in out_names:
        raise BuildError(f"outputs {out_names}: expected a 'boxes' output to rescale.")

    norm = meta.get("normalize") or {}
    mean = np.asarray(norm.get("mean") or [0.0, 0.0, 0.0], dtype=np.float64)
    std = np.asarray(norm.get("std") or [1.0, 1.0, 1.0], dtype=np.float64)
    unit = (meta.get("input") or {}).get("input_scale", "unit") == "unit"
    # x_model = (x255 · s0 − mean) / std, s0 = 1/255 for a unit-scale model.
    s0 = 1.0 / 255.0 if unit else 1.0
    scale = (s0 / std).astype(np.float32).reshape(1, 3, 1, 1)
    shift = (-mean / std).astype(np.float32).reshape(1, 3, 1, 1)

    name = original.name
    new_inputs = [helper.make_tensor_value_info(INPUT_NAME, onnx.TensorProto.FLOAT,
                                                ["batch", 3, size, size])]
    inits = [numpy_helper.from_array(scale, "ds_input_scale"),
             numpy_helper.from_array(shift, "ds_input_shift")]
    pre = []
    x = INPUT_NAME
    if spec["layout"] == "bgr":  # DeepStream hands RGB; the model wants BGR
        inits.append(numpy_helper.from_array(np.asarray([2, 1, 0], np.int64), "ds_bgr_order"))
        pre.append(helper.make_node("Gather", [x, "ds_bgr_order"], ["ds_input_bgr"],
                                    name="ds_input_bgr", axis=1))
        x = "ds_input_bgr"
    normalized = "ds_input_normalized" if letterbox else name
    pre += [helper.make_node("Mul", [x, "ds_input_scale"], ["ds_input_scaled"],
                             name="ds_input_mul"),
            helper.make_node("Add", ["ds_input_scaled", "ds_input_shift"], [normalized],
                             name="ds_input_add")]
    post = []
    if letterbox:
        new_inputs.append(helper.make_tensor_value_info(VALID_INPUT, onnx.TensorProto.FLOAT,
                                                        ["batch", 2]))
        ramp = np.arange(size, dtype=np.float32)
        pad = np.asarray(spec["pad"], np.float32).reshape(1, 3, 1, 1)
        inits += [
            numpy_helper.from_array(ramp.reshape(1, 1, size, 1), "ds_rows"),
            numpy_helper.from_array(ramp.reshape(1, 1, 1, size), "ds_cols"),
            numpy_helper.from_array(np.asarray(0, np.int64), "ds_idx_h"),
            numpy_helper.from_array(np.asarray(1, np.int64), "ds_idx_w"),
            numpy_helper.from_array(np.asarray([-1, 1, 1, 1], np.int64), "ds_shape_b111"),
            numpy_helper.from_array(pad, "ds_pad_value"),
        ]
        pre += [
            helper.make_node("Gather", [VALID_INPUT, "ds_idx_h"], ["ds_valid_h"], axis=1,
                             name="ds_valid_h"),
            helper.make_node("Gather", [VALID_INPUT, "ds_idx_w"], ["ds_valid_w"], axis=1,
                             name="ds_valid_w"),
            helper.make_node("Reshape", ["ds_valid_h", "ds_shape_b111"], ["ds_valid_h4"],
                             name="ds_valid_h4"),
            helper.make_node("Reshape", ["ds_valid_w", "ds_shape_b111"], ["ds_valid_w4"],
                             name="ds_valid_w4"),
            helper.make_node("Less", ["ds_rows", "ds_valid_h4"], ["ds_in_rows"],
                             name="ds_in_rows"),
            helper.make_node("Less", ["ds_cols", "ds_valid_w4"], ["ds_in_cols"],
                             name="ds_in_cols"),
            helper.make_node("And", ["ds_in_rows", "ds_in_cols"], ["ds_in_picture"],
                             name="ds_in_picture"),
            helper.make_node("Where", ["ds_in_picture", normalized, "ds_pad_value"], [name],
                             name="ds_repaint_pad"),
        ]
    if letterbox or spec["box_coords"] == "input_pixels":
        raw = "ds_boxes_model"
        for node in graph.node:
            node.output[:] = [raw if o == "boxes" else o for o in node.output]
            node.input[:] = [raw if i == "boxes" else i for i in node.input]
        boxes = raw
        if spec["box_coords"] == "input_pixels":
            inits.append(numpy_helper.from_array(np.asarray(size, np.float32), "ds_canvas"))
            post.append(helper.make_node("Div", [raw, "ds_canvas"], ["ds_boxes_unit"],
                                         name="ds_boxes_unit"))
            boxes = "ds_boxes_unit"
        if letterbox:
            # Upper bound per frame: [w, h, w, h] / S as [B, 1, 4].
            inits += [numpy_helper.from_array(np.asarray([1, 0, 1, 0], np.int64), "ds_whwh"),
                      numpy_helper.from_array(np.asarray([-1, 1, 4], np.int64), "ds_shape_b14"),
                      numpy_helper.from_array(np.asarray(1.0 / size, np.float32), "ds_inv_canvas"),
                      numpy_helper.from_array(np.asarray(0.0, np.float32), "ds_zero")]
            post += [
                helper.make_node("Gather", [VALID_INPUT, "ds_whwh"], ["ds_whwh_px"], axis=1,
                                 name="ds_whwh_px"),
                helper.make_node("Mul", ["ds_whwh_px", "ds_inv_canvas"], ["ds_whwh_unit"],
                                 name="ds_whwh_unit"),
                helper.make_node("Reshape", ["ds_whwh_unit", "ds_shape_b14"], ["ds_box_max"],
                                 name="ds_box_max"),
                helper.make_node("Max", [boxes, "ds_zero"], ["ds_boxes_pos"],
                                 name="ds_boxes_pos"),
                helper.make_node("Min", ["ds_boxes_pos", "ds_box_max"], ["boxes"],
                                 name="ds_boxes_clip"),
            ]
        else:
            post[-1].output[0] = "boxes"

    graph.input.remove(original)
    for i, value in enumerate(new_inputs):
        graph.input.insert(i, value)
    graph.initializer.extend(inits)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend([*pre, *nodes, *post])
    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    return name


def gpu_identity() -> dict:
    """``{"name", "compute_capability", "driver"}`` of GPU 0 — the machine an
    engine is built on is part of what it is (it loads only on that architecture)."""
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        name, cap, driver = (p.strip() for p in out.stdout.strip().splitlines()[0].split(","))
        return {"name": name, "compute_capability": cap, "driver": driver}
    except Exception:  # noqa: BLE001 - informational
        pass
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
        name = pynvml.nvmlDeviceGetName(handle)
        return {"name": name.decode() if isinstance(name, bytes) else str(name),
                "compute_capability": f"{major}.{minor}", "driver": None}
    except Exception:  # noqa: BLE001
        return {"name": None, "compute_capability": None, "driver": None}


def _config_pbtxt(name: str, max_batch: int) -> str:
    # Inputs/outputs are left to Triton's auto-complete (strict_model_config off
    # in nvinferserver): it reads them off the plan, so they cannot disagree.
    return (f'name: "{name}"\n'
            f'platform: "tensorrt_plan"\n'
            f"max_batch_size: {max_batch}\n"
            "instance_group [ { kind: KIND_GPU count: 1 } ]\n")


@contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def model_dir(repo: Path, name: str) -> Path:
    return Path(repo) / name


def is_built(repo: Path, name: str, onnx_path: Path | None = None) -> bool:
    d = model_dir(repo, name)
    try:
        meta = json.loads((d / "ds_meta.json").read_text())
    except (OSError, ValueError):
        return False
    if meta.get("build_version") != BUILD_VERSION or not (d / "1" / "model.plan").is_file():
        return False
    if onnx_path is not None:
        st = Path(onnx_path).stat()
        return meta.get("source_stamp") == [st.st_mtime_ns, st.st_size]
    return True


def read_meta(repo: Path, name: str) -> dict:
    return json.loads((model_dir(repo, name) / "ds_meta.json").read_text())


def check_source(onnx_path: Path, expect: dict | None) -> None:
    """Refuse an ONNX that is not the sender's: ``expect`` is its ``size`` and
    ``sha256`` on the box that exported it. A copy cut short (a node that crashed
    before the upload reached its disk keeps the mtime and loses the tail) must
    fail here, not as a TensorRT build of a broken graph."""
    if not expect:
        return
    if not onnx_path.is_file():
        raise BuildError(f"{onnx_path} is not here; stage it again")
    size = onnx_path.stat().st_size
    if expect.get("size") is not None and size != int(expect["size"]):
        raise BuildError(f"{onnx_path} is {size} bytes here but {expect['size']} where it "
                         f"was exported: an incomplete copy. Stage it again.")
    if expect.get("sha256"):
        digest = hashlib.sha256()
        with open(onnx_path, "rb") as fh:
            for chunk in iter(lambda: fh.read(8 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expect["sha256"]:
            raise BuildError(f"{onnx_path} differs from the exported file (SHA-256 "
                             f"{digest.hexdigest()[:12]} here, {expect['sha256'][:12]} "
                             f"there): a damaged copy. Stage it again.")


def build(onnx_path, repo, name: str, *, precision: str = "auto", max_batch: int = 8,
          force: bool = False, expect: dict | None = None, log=print) -> dict:
    """Build ``name`` into ``repo`` from ``onnx_path`` unless it is already built
    from that very file. ``expect`` (size, sha256) is checked by
    :func:`check_source` before anything is built. Returns its ``ds_meta.json``."""
    onnx_path, repo = Path(onnx_path), Path(repo)
    with _locked(repo / ".locks" / f"{name}.lock"):
        if not force and is_built(repo, name, onnx_path):
            return read_meta(repo, name)
        check_source(onnx_path, expect)
        meta = _meta_of(onnx_path)
        spec = check_meta(meta)
        size = spec["size"]
        letterbox = spec["mode"] == "letterbox"
        arch = meta.get("arch")

        from ml.trt_export.arch import (get_fp16_node_block, get_fp16_op_block,
                                        get_trt_prep, is_batch_aware,
                                        resolve_auto_precision)
        from ml.trt_export.builder import build_engine_from_onnx
        from ml.trt_export.modelopt_cast import modelopt_version

        if get_trt_prep(arch) is not None:
            raise BuildError(f"arch {arch!r} needs the EfficientNMS re-export; not on "
                             f"DeepStream yet.")
        if not is_batch_aware(arch):
            max_batch = 1
        cast_backend = "auto"
        if precision == "auto":
            precision, cast_backend = resolve_auto_precision(
                arch, modelopt_available=modelopt_version() is not None)

        final = model_dir(repo, name)
        work = repo / ".building" / f"{name}.{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        (work / "1").mkdir(parents=True)
        (work / "source").mkdir()
        started = time.monotonic()
        baked = work / "source" / "model.ds.onnx"
        original_input = bake_input(onnx_path, baked, meta, spec)
        log(f"[build] {name}: baked RGB 0-255 input ({original_input} <- {INPUT_NAME}, "
            f"{size}x{size}, {spec['mode']}); building {precision} engine, "
            f"batch 1..{max_batch}")
        hw = (size, size)
        provenance = build_engine_from_onnx(
            baked, work / "1" / "model.plan",
            min_hw=hw, opt_hw=hw, max_hw=hw, input_name=INPUT_NAME,
            precision=precision, cast_backend=cast_backend,
            extra_fp32_ops=get_fp16_op_block(arch),
            node_block_substrings=get_fp16_node_block(arch),
            min_batch=1, opt_batch=max_batch, max_batch=max_batch,
            extra_inputs={VALID_INPUT: (2,)} if letterbox else None)
        st = onnx_path.stat()
        ds_meta = {
            "build_version": BUILD_VERSION,
            "name": name,
            "arch": arch,
            "classes": {str(k): v for k, v in (meta.get("class_map") or {}).items()},
            "input": {"name": INPUT_NAME, "size": size, "format": "rgb", "range": "0-255",
                      "resize": ("letterbox bottom-right" if letterbox
                                 else "stretch to square"),
                      "mode": spec["mode"],
                      **({"valid_input": VALID_INPUT, "pad_value": spec["pad"],
                          "model_layout": spec["layout"]} if letterbox else {})},
            "max_batch": max_batch,
            "precision": provenance.get("precision"),
            "provenance": provenance,
            "source": str(onnx_path),
            "source_stamp": [st.st_mtime_ns, st.st_size],
            "built_s": round(time.monotonic() - started, 1),
            "built_on": gpu_identity(),
        }
        (work / "ds_meta.json").write_text(json.dumps(ds_meta, indent=2, default=str))
        (work / "config.pbtxt").write_text(_config_pbtxt(name, max_batch))
        shutil.copy2(onnx_path.with_suffix(".meta.json"), work / "source" / "model.meta.json")
        if final.exists():
            shutil.rmtree(final)
        work.rename(final)
        log(f"[build] {name}: {ds_meta['precision']} engine in {ds_meta['built_s']} s")
        return ds_meta


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("onnx")
    ap.add_argument("repo")
    ap.add_argument("name")
    ap.add_argument("--precision", default="auto")
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--expect", default="", help="JSON {size, sha256} of the ONNX (check_source)")
    ap.add_argument("--result", default="", help="write the ds_meta.json result here too")
    a = ap.parse_args()
    try:
        result = build(a.onnx, a.repo, a.name, precision=a.precision, max_batch=a.max_batch,
                       force=a.force, expect=json.loads(a.expect) if a.expect else None)
    except BuildError as exc:
        if a.result:
            Path(a.result).write_text(json.dumps({"build_error": str(exc)}))
        raise SystemExit(f"BuildError: {exc}")
    if a.result:
        Path(a.result).write_text(json.dumps(result, default=str))
    print(json.dumps(result, indent=2, default=str))
