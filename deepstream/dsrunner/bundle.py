"""Package a model as a DeepStream/Triton bundle for the VMS team.

``python3 -m dsrunner.bundle request.json`` or ``POST /bundles/build`` on the
service. The bundle is what their DeepStream 9.1 pipeline attaches between
``nvstreammux`` and their ``nvmsgconv`` → Kafka: our model, its box parser and
our tracker, configured exactly as the ``ds-eval`` video evals run them, so the
numbers we measured are the behaviour they get::

    <name>/
      README.md                     integration guide (written for the VMS team)
      MANIFEST.json                 versions, model, classes, I/O contract, sha256 of every file
      model_repository/<model>/     Triton: config.pbtxt + 1/model.plan (TensorRT 10.16)
      deepstream/
        config_infer.txt            nvinferserver (paths relative to this file)
        labels.txt
        libnvds_chachka.so          box parser (output tensors -> objects) and, for
                                    letterboxed models, the custom processor that
                                    feeds the engine each frame's picture size
                                    (built against DS 9.1)
        tracker_nvsort.yml          NvSORT, the eval's tracker config
        deepstream_app.txt          reference pipeline: file -> mux -> us -> Kafka sink
      source/                       parser source + the ONNX the engine was built from

A person pipeline (``people_detect_first`` / ``people_gate_full``) adds the
person detector as ``model_repository/person_detector/`` with
``deepstream/config_infer_people.txt`` (first stage), makes ``config_infer.txt``
a second stage on the person regions, ships ``libnvdsgst_chachka.so`` (the
``chachkaregions`` / ``chachkamerge`` elements, source in ``gstplugin/``) and a
``run_pipeline.sh`` instead of ``deepstream_app.txt`` (deepstream-app cannot
host the region elements).

The engine comes from the engine store (built if missing, as for an eval); the
parser is compiled once per source hash into ``<store>/parsers/``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from dsrunner import build as ds_build
from dsrunner import regions

BUNDLE_VERSION = 2
PARSER_DIR = Path(__file__).with_name("parser")
GST_DIR = Path(__file__).with_name("gstplugin")
GST_LIB = "libnvdsgst_chachka.so"
DETECTOR_TRITON_NAME = "person_detector"
#: nvinferserver unique_ids of the two stages of a person pipeline.
DETECTOR_GIE_ID = 1
MODEL_GIE_ID = 2
PARSER_FUNC = "NvDsInferParseChachkaDetr"
PARSER_LIB = "libnvds_chachka.so"
PROCESS_FUNC = "CreateInferServerCustomProcess"
TRACKER = Path(__file__).with_name("nvsort.yml")
DEEPSTREAM = "9.1"
TRITON = "2.67.0"
IMAGE = "nvcr.io/nvidia/deepstream:9.1-triton-multiarch"


class BundleError(RuntimeError):
    pass


def safe_name(name: str) -> str:
    """A Triton model / directory name: letters, digits, ``_`` and ``-``."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    if not cleaned:
        raise BundleError(f"no usable model name in {name!r}")
    return cleaned[:64]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy(src: Path, dst: Path, wait_s: float = 300.0) -> None:
    """``shutil.copy2`` that waits out the shared data mount (rclone): a file in
    a directory renamed moments ago (a fresh engine build) is listed but fails to
    read with ENOENT until rclone finishes uploading it from its cache."""
    deadline = time.monotonic() + wait_s
    delay = 2.0
    while True:
        try:
            shutil.copy2(src, dst)
            return
        except FileNotFoundError:
            if time.monotonic() > deadline or not os.path.lexists(src):
                raise
            time.sleep(delay)
            delay = min(delay * 1.5, 20.0)


def _compile(src_dir: Path, lib_name: str, cache_root: Path, log=print) -> Path:
    """``lib_name`` built from ``src_dir``'s Makefile, compiled once per source hash
    into ``cache_root`` (this image has DeepStream's headers and g++)."""
    digest = hashlib.sha256()
    for f in sorted(src_dir.iterdir()):
        if f.is_file():
            digest.update(f.name.encode() + b"\0" + f.read_bytes())
    out_dir = Path(cache_root) / digest.hexdigest()[:12]
    lib = out_dir / lib_name
    if lib.is_file():
        return lib
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f".{lib_name}.{os.getpid()}"
    proc = subprocess.run(["make", "-s", "-B", "-C", str(src_dir), f"OUT={tmp}"],
                          capture_output=True, text=True)
    if proc.returncode != 0 or not tmp.is_file():
        raise BundleError(f"{lib_name} build failed:\n{proc.stdout}\n{proc.stderr}")
    os.replace(tmp, lib)
    log(f"[bundle] compiled {lib_name} -> {lib}")
    return lib


def compile_parser(cache_root: Path, log=print) -> Path:
    """``libnvds_chachka.so`` (parser + custom processor) for the current source."""
    return _compile(PARSER_DIR, PARSER_LIB, cache_root, log)


def compile_gst_plugin(cache_root: Path, log=print) -> Path:
    """``libnvdsgst_chachka.so`` (the person pipeline's chachkaregions and
    chachkamerge elements) for the current source."""
    return _compile(GST_DIR, GST_LIB, cache_root, log)


def _thresholds(classes: dict, threshold) -> dict[int, float]:
    """Per-class confidence floor: one number for every class, or ``{name|id: value}``."""
    ids = sorted(int(k) for k in classes)
    if isinstance(threshold, dict):
        by_name = {v: int(k) for k, v in classes.items()}
        out = {i: 0.3 for i in ids}
        for key, value in threshold.items():
            cid = by_name.get(key, None)
            if cid is None:
                try:
                    cid = int(key)
                except ValueError:
                    raise BundleError(f"threshold for unknown class {key!r}") from None
            out[cid] = float(value)
        return out
    return {i: float(threshold) for i in ids}


def infer_config(*, model: str, max_batch: int, interval: int, classes: dict,
                 thresholds: dict[int, float], letterbox: bool = False,
                 unique_id: int = 1, labels: str = "labels.txt",
                 on_regions_of: int | None = None, role: str = "") -> str:
    """nvinferserver config for one model. ``on_regions_of`` makes it the second
    stage of a person pipeline: it runs on the region objects (class
    :data:`regions.REGION_CLASS`) that ``chachkaregions`` left under that gie id,
    each cropped from the full-resolution frame."""
    per_class = "\n".join(
        f"      per_class_params {{ key: {cid} value {{ pre_threshold: {thr:g} }} }}"
        for cid, thr in sorted(thresholds.items()))
    what = "the full frame from nvstreammux" if on_regions_of is None else (
        "each region (a person crop from chachkaregions), cut from the full-resolution frame")
    if letterbox:
        how = f"""# Input: {what}, converted to RGB and fitted to the
# model's square input keeping its aspect ratio (padded bottom-right). The
# custom processor in libnvds_chachka.so gives the engine each picture's
# size (its second input, valid_hw); the engine repaints the padding with the
# colour the model was trained on, then scales and normalizes. The 0-255 values
# go in as-is."""
        aspect = """    tensor_name: "input_rgb255"
    # Keep these two: the engine's padding repaint assumes this exact layout.
    maintain_aspect_ratio: 1
    symmetric_padding: 0"""
        extra = f"""    # Fills valid_hw per frame (letterboxed model): do not remove.
    custom_process_funcion: "{PROCESS_FUNC}"
"""
    else:
        how = f"""# Input: {what}, converted to RGB and stretched to the
# model's square input; the 0-255 values go in as-is (scaling and mean/std are
# inside the engine)."""
        aspect = "    maintain_aspect_ratio: 0"
        extra = ""
    if on_regions_of is None:
        control = f"""input_control {{
  process_mode: PROCESS_MODE_FULL_FRAME
  # Run the model on every (interval + 1)-th frame; the tracker carries boxes in between.
  interval: {interval}
}}"""
        out_note = ""
    else:
        # async_mode off: it would skip objects without a tracker id, and the
        # tracker runs after both stages. bbox_filter 1 px: never skip a region.
        control = f"""input_control {{
  # Second stage: every region object chachkaregions attached (gie {on_regions_of},
  # class {regions.REGION_CLASS}). Regions only exist on frames the detector ran on.
  process_mode: PROCESS_MODE_CLIP_OBJECTS
  operate_on_gie_id: {on_regions_of}
  operate_on_class_ids: [{regions.REGION_CLASS}]
  interval: 0
  async_mode: false
  object_control {{
    bbox_filter {{
      min_width: 1
      min_height: 1
    }}
  }}
}}"""
        out_note = ("\n# Boxes come back in frame coordinates (nvinferserver adds the region's"
                    "\n# offset); chachkamerge then de-duplicates them per frame.")
    pool = 4 if on_regions_of is None else 16
    return f"""# nvinferserver config for {model}{role}: Triton in-process, our engine, our parser.
# Generated by Chackalica (dsrunner/bundle.py). Paths are relative to this file.
#
{how}
# Output: one object per detection in the frame metadata, class ids as in
# {labels}, boxes in nvstreammux frame coordinates.{out_note}
infer_config {{
  unique_id: {unique_id}
  gpu_ids: [0]
  max_batch_size: {max_batch}
  backend {{
    triton {{
      model_name: "{model}"
      version: -1
      model_repo {{
        root: "../model_repository"
        strict_model_config: false
        log_level: 1
      }}
    }}
  }}
  preprocess {{
    network_format: IMAGE_FORMAT_RGB
    tensor_order: TENSOR_ORDER_LINEAR
{aspect}
    frame_scaling_hw: FRAME_SCALING_HW_DEFAULT
    frame_scaling_filter: 1
    normalize {{
      scale_factor: 1.0
    }}
  }}
  postprocess {{
    labelfile_path: "{labels}"
    detection {{
      num_detected_classes: {len(classes)}
{per_class}
      custom_parse_bbox_func: "{PARSER_FUNC}"
      simple_cluster {{
        threshold: {min(thresholds.values()):g}
      }}
    }}
  }}
  custom_lib {{
    path: "./{PARSER_LIB}"
  }}
  extra {{
    copy_input_to_host_buffers: false
    output_buffer_pool_size: {pool}
{extra}  }}
}}
{control}
"""


def deepstream_app_config(*, max_batch: int) -> str:
    return f"""# Reference pipeline for deepstream-app (DeepStream {DEEPSTREAM}):
#   file/RTSP source -> nvstreammux -> our model (config_infer.txt) -> NvSORT
#   -> fakesink, plus a disabled Kafka sink (sink1) showing where nvmsgconv /
#   nvmsgbroker attach. Run from this directory:
#     deepstream-app -c deepstream_app.txt
# Replace the source uri and the streammux size with your own; set sink1
# enable=1 and its conn-str/topic to publish to Kafka.

[application]
enable-perf-measurement=1
perf-measurement-interval-sec=5

[source0]
enable=1
# 3 = multi-URI; 4 = RTSP
type=3
uri=file:///path/to/clip.mp4
num-sources=1
gpu-id=0
cudadec-memtype=0

[streammux]
gpu-id=0
live-source=0
batch-size={max_batch}
batched-push-timeout=40000
# Classic nvstreammux scales every camera to this size: use the cameras' native
# resolution (small objects lose detail when it is lower), or run with
# USE_NEW_NVSTREAMMUX=yes, which keeps every frame at its own size.
width=1920
height=1080
enable-padding=0
nvbuf-memory-type=0

[primary-gie]
enable=1
# 1 = nvinferserver (Triton)
plugin-type=1
gpu-id=0
config-file=config_infer.txt

[tracker]
enable=1
tracker-width=640
tracker-height=384
ll-lib-file=/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so
ll-config-file=tracker_nvsort.yml
gpu-id=0

[sink0]
enable=1
# 1 = fakesink
type=1
sync=0

[sink1]
enable=0
# 6 = nvmsgconv + nvmsgbroker
type=6
msg-conv-payload-type=0
msg-conv-msg2p-new-api=1
msg-conv-frame-interval=1
msg-broker-proto-lib=/opt/nvidia/deepstream/deepstream/lib/libnvds_kafka_proto.so
msg-broker-conn-str=kafka-host;9092
topic=detections
sync=0

[osd]
enable=0

[tiled-display]
enable=0
"""


README = """# {title}

A detector packaged for DeepStream {deepstream} with Triton {triton} (TensorRT
{tensorrt}). It runs inside your pipeline between `nvstreammux` and your
`nvmsgconv` → Kafka: our model, the parser that turns its outputs into objects,
and the tracker that gives them track ids, configured exactly as our video
evaluations ran them.

```
your sources → nvstreammux ─► nvinferserver (deepstream/config_infer.txt) ─► nvtracker (deepstream/tracker_nvsort.yml) ─► your nvmsgconv → Kafka
```

## Requirements

- Container `{image}` (or a host with DeepStream {deepstream}, Triton {triton},
  TensorRT {tensorrt} exactly: an engine only loads on the TensorRT that built it).
- GPU: the engine was built on **{gpu}** ({compute}). It loads only on GPUs of the
  same architecture; on any other GPU, rebuild it from `source/model.ds.onnx`
  (ask us — the precision recipe matters, it is not a plain `trtexec` call).

## Add it to your pipeline

`nvinferserver`, then `nvtracker`, both pointing at the files in `deepstream/`
(paths inside the configs are relative to the config files, so the folder can
live anywhere):

```
... ! nvstreammux name=mux batch-size=N width=W height=H !
  nvinferserver config-file-path=<bundle>/deepstream/config_infer.txt !
  nvtracker ll-lib-file=/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so \\
            ll-config-file=<bundle>/deepstream/tracker_nvsort.yml tracker-width=640 tracker-height=384 !
  nvmsgconv ... ! nvmsgbroker ...
```

`deepstream/deepstream_app.txt` is the same pipeline as a `deepstream-app`
config (file source, fakesink, and a disabled Kafka sink): point its `uri` at a
clip and run `deepstream-app -c deepstream_app.txt` from `deepstream/` to check
the bundle on your machine.

**Batch size.** Any `nvstreammux batch-size` works: the engine takes up to
**{max_batch}** frames per call and `nvinferserver` splits bigger batches into
calls of that size. It only matters for throughput — if you batch more cameras
than {max_batch}, ask us for a build matching your count.

**Resolution.** {resolution}

## What you get per frame (NvDsBatchMeta)

One `NvDsObjectMeta` per detection on the frame it was detected on:

| field | value |
|---|---|
| `class_id`, `obj_label` | {class_list} (`deepstream/labels.txt`) |
| `confidence` | model score, ≥ the per-class floor in `config_infer.txt` ({thresholds}) |
| `rect_params` | box in `nvstreammux` frame pixels |
| `object_id` | NvSORT track id (set by `nvtracker`; untracked boxes keep `UNTRACKED_OBJECT_ID`) |
| `unique_component_id` | 1 |

The model runs on every {every} frame (`interval: {interval}`); on the frames in
between, `nvtracker` carries the tracked boxes forward. `source_id`,
`frame_num` and timestamps are untouched, so every object reaches Kafka with its
camera and time.

## Files

See `MANIFEST.json` for versions, the model's provenance and a sha256 of every
file.
"""


TRACKER_LIB = "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so"


def regions_props(pipeline: str, region_cfg: dict, person_id: int) -> str:
    """``chachkaregions`` properties for a pipeline and its region knobs."""
    if pipeline == regions.GATE:
        props = {"mode": "gate"}
    else:
        props = {"mode": "crops", "expand-ratio": float(region_cfg.get("expand_ratio") or 0.0),
                 "min-box-size": float(region_cfg.get("min_box_size") or 0.0)}
    props.update({"min-person-box-area": float(region_cfg.get("min_person_box_area") or 0.0),
                  "detector-gie-id": DETECTOR_GIE_ID, "person-class-id": int(person_id),
                  "region-class-id": regions.REGION_CLASS})
    return " ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in props.items())


def merge_props(region_cfg: dict) -> str:
    return (f"model-gie-id={MODEL_GIE_ID} region-gie-id={DETECTOR_GIE_ID} "
            f"region-class-id={regions.REGION_CLASS} "
            f"nms-iou={float(region_cfg.get('merge_nms_iou', 0.5)):g}")


def people_pipeline_script(*, pipeline: str, region_cfg: dict, person_id: int) -> str:
    return f"""#!/usr/bin/env bash
# Reference pipeline for this bundle (DeepStream {DEEPSTREAM}, gst-launch):
#   source -> nvstreammux -> person detector -> chachkaregions -> model on the
#   regions -> chachkamerge -> NvSORT -> fakesink
# Usage, from anywhere:  ./run_pipeline.sh file:///path/to/clip.mp4  (or rtsp://...)
# Replace fakesink with your nvmsgconv ! nvmsgbroker to publish to Kafka.
set -euo pipefail
HERE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
URI="${{1:?usage: $0 <uri>}}"
# chachkaregions / chachkamerge live in {GST_LIB} next to this script.
export GST_PLUGIN_PATH="$HERE${{GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}}"
# Every frame keeps its own size: the person crops come from full resolution.
export USE_NEW_NVSTREAMMUX=yes
cd "$HERE"
exec gst-launch-1.0 -e \\
  nvurisrcbin uri="$URI" ! mux.sink_0 \\
  nvstreammux name=mux batch-size=1 ! \\
  nvinferserver config-file-path=config_infer_people.txt ! \\
  chachkaregions {regions_props(pipeline, region_cfg, person_id)} ! \\
  nvinferserver config-file-path=config_infer.txt ! \\
  chachkamerge {merge_props(region_cfg)} ! \\
  nvtracker ll-lib-file={TRACKER_LIB} \\
            ll-config-file=tracker_nvsort.yml tracker-width=640 tracker-height=384 ! \\
  fakesink sync=false
"""


README_PEOPLE = """# {title}

A two-stage person pipeline packaged for DeepStream {deepstream} with Triton
{triton} (TensorRT {tensorrt}): a **person detector** runs on the frame, each
person becomes a crop (*region*), and **our model** runs on the regions, cut
from the full-resolution frame. Configured exactly as our video evaluations
ran it (`{pipeline}`), so the numbers we measured are the behaviour you get.

```
your sources → nvstreammux
  ─► nvinferserver  deepstream/config_infer_people.txt   person detector (unique_id 1)
  ─► chachkaregions                                      people → regions ({region_text})
  ─► nvinferserver  deepstream/config_infer.txt          our model on every region (unique_id 2)
  ─► chachkamerge                                        boxes merged per frame, regions removed
  ─► nvtracker      deepstream/tracker_nvsort.yml
  ─► your nvmsgconv → Kafka
```

`chachkaregions` and `chachkamerge` are two small metadata-only GStreamer
elements in `deepstream/{gst_lib}` (source in `source/gstplugin/`). They do not
touch pixels. Put the folder on `GST_PLUGIN_PATH`.

## Requirements

- Container `{image}` (or a host with DeepStream {deepstream}, Triton {triton},
  TensorRT {tensorrt} exactly: an engine only loads on the TensorRT that built it).
- GPU: the engines were built on **{gpu}** ({compute}). They load only on GPUs of
  the same architecture; on any other GPU, ask us for a rebuild (the precision
  recipe matters, it is not a plain `trtexec` call).
- `USE_NEW_NVSTREAMMUX=yes`, so every frame keeps the camera's own resolution:
  person crops then come from full-resolution pixels, as in training. (With
  classic `nvstreammux`, set its `width`/`height` to the cameras' native size.)

## Add it to your pipeline

```
export GST_PLUGIN_PATH=<bundle>/deepstream:$GST_PLUGIN_PATH
export USE_NEW_NVSTREAMMUX=yes
... ! nvstreammux name=mux batch-size=N !
  nvinferserver config-file-path=<bundle>/deepstream/config_infer_people.txt !
  chachkaregions {regions_props} !
  nvinferserver config-file-path=<bundle>/deepstream/config_infer.txt !
  chachkamerge {merge_props} !
  nvtracker ll-lib-file=/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so \\
            ll-config-file=<bundle>/deepstream/tracker_nvsort.yml tracker-width=640 tracker-height=384 !
  nvmsgconv ... ! nvmsgbroker ...
```

Keep the `chachkaregions` / `chachkamerge` properties as written: they are
the settings the model was trained and evaluated with. `deepstream/run_pipeline.sh <uri>`
runs the same pipeline with `gst-launch-1.0` into a fakesink, to check the
bundle on your machine.

**Batch size.** Any `nvstreammux batch-size` works. The detector takes up to
**{det_batch}** frames per call and the model up to **{max_batch}** regions per
call; `nvinferserver` splits bigger batches. A frame with many people simply
means more region calls.

## What you get per frame (NvDsBatchMeta)

After `chachkamerge`, one `NvDsObjectMeta` per detection of our model:

| field | value |
|---|---|
| `class_id`, `obj_label` | {class_list} (`deepstream/labels.txt`) |
| `confidence` | model score, ≥ the per-class floor in `config_infer.txt` ({thresholds}) |
| `rect_params` | box in `nvstreammux` frame pixels |
| `object_id` | NvSORT track id (set by `nvtracker`) |
| `unique_component_id` | 2 |

Person boxes are used only to find the regions and are removed by
`chachkaregions` (set `keep-people=true` to keep them on the frame, as
`unique_component_id` 1 / `person`; they would then be tracked too).
The detector runs on every {every} frame (`interval: {interval}` in
`config_infer_people.txt`); the model runs on every region of those frames, and
`nvtracker` carries the tracked boxes in between. `source_id`, `frame_num` and
timestamps are untouched.

## Files

See `MANIFEST.json` for versions, both models' provenance, the region settings
and a sha256 of every file.
"""


def _gpu() -> tuple[str, str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=10).stdout.strip().splitlines()[0]
        name, cap = (p.strip() for p in out.split(","))
        return name, f"compute capability {cap}"
    except Exception:  # noqa: BLE001 - informational
        return "unknown", "compute capability unknown"


RESOLUTION_SQUARE = """Classic `nvstreammux` rescales every camera to its
`width`/`height`. Use the cameras' native resolution (smaller loses small-object
detail the model needs), or `USE_NEW_NVSTREAMMUX=yes`, which keeps each frame at
its own size. Either way the model sees the whole frame stretched to
{size}×{size}."""

RESOLUTION_LETTERBOX = """The model sees each frame fitted into {size}×{size}
with its aspect ratio kept (any mix of aspect ratios works, per frame). The
frame it fits is the one `nvstreammux` outputs, so that frame must have the
camera's real shape: run `USE_NEW_NVSTREAMMUX=yes` (every frame keeps its own
size — recommended), or with classic `nvstreammux` set `width`/`height` to the
cameras' native resolution and keep `enable-padding=0` (padding there would
look like picture to the model; a camera of a different aspect ratio would be
stretched)."""


def _engine(request: dict, repo: Path, name: str, onnx_path, max_batch: int, log) -> dict:
    if request.get("use_existing"):
        # Built elsewhere (a build node, for another GPU) and already unpacked
        # into the store: package it as it is, never rebuild it here.
        if not ds_build.is_built(repo, name):
            raise BundleError(f"engine {name} is not in {repo}")
        meta = ds_build.read_meta(repo, name)
    else:
        meta = ds_build.build(onnx_path, repo, name, max_batch=max_batch,
                              precision=request.get("precision") or "auto", log=log)
    if int(meta.get("max_batch") or 1) < max_batch:
        raise BundleError(f"engine {name} takes batch ≤ {meta.get('max_batch')}; "
                          f"asked for {max_batch} (arch {meta.get('arch')!r} is not batch-aware)")
    return meta


def _copy_model(stage: Path, repo: Path, engine: str, triton_name: str, meta: dict) -> None:
    mdir = stage / "model_repository" / triton_name
    (mdir / "1").mkdir(parents=True)
    _copy(ds_build.model_dir(repo, engine) / "1" / "model.plan", mdir / "1" / "model.plan")
    (mdir / "config.pbtxt").write_text(ds_build._config_pbtxt(triton_name, int(meta["max_batch"])))


def _labels(classes: dict) -> tuple[list[int], str]:
    ids = sorted(int(k) for k in classes)
    if ids != list(range(len(ids))):
        raise BundleError(f"class ids must be 0..N-1 for labels.txt, got {ids}")
    return ids, "".join(f"{classes[str(i)]}\n" for i in ids)


def build_bundle(request: dict, log=print) -> dict:
    """Build (or reuse) the engine(s), then write ``request['output_path']`` (a
    ``.tar.gz``). Returns the manifest.

    ``request['pipeline']`` ``people_detect_first`` / ``people_gate_full`` (with
    ``detector`` ``{name, onnx_path, score_threshold}`` and ``regions``
    ``{expand_ratio, min_box_size, min_person_box_area, merge_nms_iou}``) packages
    the two-stage person pipeline: the detector engine as a second Triton model
    and ``libnvdsgst_chachka.so`` for the region step. The detector is always
    built here (``use_existing`` only covers the model's engine)."""
    started = time.monotonic()
    out = Path(request["output_path"])
    if not out.name.endswith(".tar.gz"):
        raise BundleError(f"output_path must end in .tar.gz: {out}")
    repo = Path(request["repo"])
    model = safe_name(request.get("model_name") or request["engine_name"])
    max_batch = max(1, int(request.get("max_batch") or 8))
    interval = max(0, int(request.get("interval") or 0))
    pipeline = request.get("pipeline") or "raw"
    people = pipeline in regions.PIPELINES
    if pipeline != "raw" and not people:
        raise BundleError(f"pipeline {pipeline!r} cannot be bundled yet (raw, "
                          f"{', '.join(regions.PIPELINES)})")

    meta = _engine(request, repo, request["engine_name"], request.get("onnx_path"), max_batch, log)
    classes = {str(k): v for k, v in (meta.get("classes") or {}).items()}
    if not classes:
        raise BundleError("the model has no class map")
    thresholds = _thresholds(classes, request.get("threshold", 0.3))
    parser = compile_parser(repo.parent / "parsers", log=log)

    det = det_meta = det_classes = None
    region_cfg: dict = {}
    person_id = 0
    det_floor = 0.5
    if people:
        det = request.get("detector") or {}
        if not det.get("name") or not det.get("onnx_path"):
            raise BundleError(f"the {pipeline} pipeline needs detector {{name, onnx_path}}")
        det_meta = _engine({"precision": "auto"}, repo, det["name"], det["onnx_path"],
                           max_batch, log)
        det_classes = {str(k): v for k, v in (det_meta.get("classes") or {}).items()}
        by_name = {v: int(k) for k, v in det_classes.items()}
        person_id = int(det.get("person_id", by_name.get("person", 0)))
        det_floor = float(det.get("score_threshold") or 0.5)
        region_cfg = {"expand_ratio": 0.0, "min_box_size": 0.0, "min_person_box_area": 0.0,
                      "merge_nms_iou": 0.5, **(request.get("regions") or {})}
        gst_plugin = compile_gst_plugin(repo.parent / "parsers", log=log)

    stem = out.name[: -len(".tar.gz")]
    stage_root = out.parent / f".{stem}.staging.{os.getpid()}"
    shutil.rmtree(stage_root, ignore_errors=True)
    stage = stage_root / stem
    try:
        engine_dir = ds_build.model_dir(repo, request["engine_name"])
        _copy_model(stage, repo, request["engine_name"], model, meta)

        ds = stage / "deepstream"
        ds.mkdir()
        ids, labels_text = _labels(classes)
        (ds / "labels.txt").write_text(labels_text)
        letterbox = meta["input"].get("mode") == "letterbox"
        (ds / "config_infer.txt").write_text(infer_config(
            model=model, max_batch=max_batch, interval=0 if people else interval,
            classes=classes, thresholds=thresholds, letterbox=letterbox,
            unique_id=MODEL_GIE_ID if people else 1,
            on_regions_of=DETECTOR_GIE_ID if people else None,
            role=" (second stage: on the person regions)" if people else ""))
        _copy(parser, ds / PARSER_LIB)
        (ds / "tracker_nvsort.yml").write_text(request.get("tracker_yaml") or TRACKER.read_text())

        src = stage / "source"
        (src / "parser").mkdir(parents=True)
        for f in PARSER_DIR.iterdir():
            if f.is_file():
                _copy(f, src / "parser" / f.name)
        _copy(engine_dir / "source" / "model.ds.onnx", src / "model.ds.onnx")
        _copy(engine_dir / "source" / "model.meta.json", src / "model.meta.json")

        if people:
            _copy_model(stage, repo, det["name"], DETECTOR_TRITON_NAME, det_meta)
            det_ids, det_labels = _labels(det_classes)
            (ds / "labels_people.txt").write_text(det_labels)
            (ds / "config_infer_people.txt").write_text(infer_config(
                model=DETECTOR_TRITON_NAME, max_batch=max_batch, interval=interval,
                classes=det_classes, thresholds={i: det_floor for i in det_ids},
                letterbox=det_meta["input"].get("mode") == "letterbox",
                unique_id=DETECTOR_GIE_ID, labels="labels_people.txt",
                role=" (first stage: the person detector)"))
            _copy(gst_plugin, ds / GST_LIB)
            script = ds / "run_pipeline.sh"
            script.write_text(people_pipeline_script(pipeline=pipeline, region_cfg=region_cfg,
                                                     person_id=person_id))
            script.chmod(0o755)
            (src / "gstplugin").mkdir()
            for f in GST_DIR.iterdir():
                if f.is_file():
                    _copy(f, src / "gstplugin" / f.name)
            det_dir = ds_build.model_dir(repo, det["name"])
            _copy(det_dir / "source" / "model.ds.onnx", src / "detector.ds.onnx")
            _copy(det_dir / "source" / "model.meta.json", src / "detector.meta.json")
        else:
            (ds / "deepstream_app.txt").write_text(deepstream_app_config(max_batch=max_batch))

        built_on = meta.get("built_on") or {}
        if built_on.get("name"):
            gpu = built_on["name"]
            compute = f"compute capability {built_on.get('compute_capability') or 'unknown'}"
        else:
            gpu, compute = _gpu()
        provenance = meta.get("provenance") or {}
        size = int(meta["input"]["size"])
        names = [classes[str(i)] for i in ids]
        manifest = {
            "bundle_kind": "deepstream_triton",
            "bundle_version": BUNDLE_VERSION,
            "name": stem,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "runtime": {"deepstream": DEEPSTREAM, "triton": TRITON, "image": IMAGE,
                        "tensorrt": provenance.get("tensorrt_version"),
                        "gpu": gpu, "gpu_arch": compute},
            "pipeline": pipeline,
            "model": {"triton_name": model, "arch": meta.get("arch"),
                      "precision": meta.get("precision"), "max_batch": int(meta["max_batch"]),
                      "engine": request["engine_name"], "build": provenance},
            "input": {"tensor": meta["input"]["name"], "shape": [3, size, size],
                      "format": "RGB", "range": "0-255 float, no normalization",
                      "resize": ((("each person region" if people else "full frame")
                                  + " fitted keeping aspect, padded bottom-right "
                                  "(maintain_aspect_ratio 1, symmetric_padding 0)") if letterbox
                                 else ("each person region" if people else "full frame")
                                 + " stretched to square (no letterbox)"),
                      **({"extra_input": {"tensor": meta["input"].get("valid_input"),
                                          "shape": [2], "filled_by": f"{PARSER_LIB}:{PROCESS_FUNC}",
                                          "meaning": "rows, columns of picture in the input"}}
                         if letterbox else {})},
            "output": {"objects": "NvDsObjectMeta per detection",
                       "classes": names, "thresholds": {names[k]: v for k, v in thresholds.items()},
                       "interval": interval, "tracker": "NvSORT (deepstream/tracker_nvsort.yml)",
                       "parser": {"library": PARSER_LIB, "function": PARSER_FUNC},
                       **({"unique_component_id": MODEL_GIE_ID} if people else {})},
            "source": request.get("source") or {},
        }
        if people:
            dprov = det_meta.get("provenance") or {}
            manifest["detector"] = {
                "triton_name": DETECTOR_TRITON_NAME, "arch": det_meta.get("arch"),
                "precision": det_meta.get("precision"), "max_batch": int(det_meta["max_batch"]),
                "engine": det["name"], "build": dprov, "classes": det_classes,
                "person_class_id": person_id, "score_threshold": det_floor,
                "input_size": int(det_meta["input"]["size"]),
                "checkpoint": det.get("checkpoint"),
            }
            manifest["regions"] = {
                "element_library": GST_LIB, "region_class_id": regions.REGION_CLASS,
                "detector_gie_id": DETECTOR_GIE_ID, "model_gie_id": MODEL_GIE_ID,
                **region_cfg,
                "chachkaregions": regions_props(pipeline, region_cfg, person_id),
                "chachkamerge": merge_props(region_cfg),
            }
        fmt = dict(
            title=request.get("title") or stem, deepstream=DEEPSTREAM, triton=TRITON,
            tensorrt=provenance.get("tensorrt_version"), image=IMAGE, gpu=gpu, compute=compute,
            max_batch=int(meta["max_batch"]), size=size,
            class_list=", ".join(f"`{i}` {n}" for i, n in enumerate(names)),
            thresholds=", ".join(f"{names[k]} {v:g}" for k, v in thresholds.items()),
            interval=interval, every="" if interval == 0 else f"{interval + 1}th ")
        if people:
            region_text = ("whole frame when a person is found" if pipeline == regions.GATE else
                           f"min area {region_cfg['min_person_box_area']:g} px², expand "
                           f"{region_cfg['expand_ratio']:g}, grown to ≥ {region_cfg['min_box_size']:g} px")
            readme = README_PEOPLE.format(
                **fmt, pipeline=pipeline, region_text=region_text, gst_lib=GST_LIB,
                det_batch=int(det_meta["max_batch"]),
                regions_props=regions_props(pipeline, region_cfg, person_id),
                merge_props=merge_props(region_cfg))
        else:
            readme = README.format(**fmt, resolution=(
                RESOLUTION_LETTERBOX if letterbox else RESOLUTION_SQUARE).format(size=size))
        (stage / "README.md").write_text(readme)
        files = sorted(p for p in stage.rglob("*") if p.is_file())
        manifest["files"] = {str(p.relative_to(stage)): {"sha256": _sha256(p),
                                                         "bytes": p.stat().st_size}
                             for p in files}
        (stage / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, default=str))

        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.name}.{os.getpid()}")
        def _mode(info: tarfile.TarInfo) -> tarfile.TarInfo:
            # The staging dir may be on the rclone mount, which drops chmod.
            if info.isdir() or info.name.endswith(".sh"):
                info.mode = 0o755
            elif info.isfile():
                info.mode = 0o644
            return info

        with tarfile.open(tmp, "w:gz") as tar:
            tar.add(stage, arcname=stem, filter=_mode)
        os.replace(tmp, out)
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
    manifest["bundle_path"] = str(out)
    manifest["bundle_bytes"] = out.stat().st_size
    manifest["engine_meta"] = meta
    if det_meta is not None:
        manifest["detector_engine_meta"] = det_meta
    manifest["built_s"] = round(time.monotonic() - started, 1)
    log(f"[bundle] wrote {out} ({manifest['bundle_bytes'] / 1e6:.1f} MB) in {manifest['built_s']} s")
    return manifest


if __name__ == "__main__":
    result = build_bundle(json.loads(Path(sys.argv[1]).read_text()))
    result.pop("files", None)
    print(json.dumps(result, indent=2, default=str))
