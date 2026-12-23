"""One video eval through DeepStream: ``python3 -m dsrunner.evaluate request.json``.

Clips run in **groups** (``request["group"]``, default 8, at most the engine's
max batch), one pipeline per group::

    nvurisrcbin ×N (NVDEC) -> nvstreammux (the clips' own size, batch N)
      -> nvinferserver  (Triton in-process; the model on every ``stride``-th
                         batch: ``interval = stride - 1``)
      -> [parse probe]  (output tensors -> boxes; attached as objects)
      -> nvtracker      (NvSORT on every frame, as production runs it)
      -> [record probe] (boxes + the tracker id of each -> the clip's file)
      -> fakesink

**Person pipelines** (``request["pipeline"]`` ``people_detect_first`` or
``people_gate_full``, with ``request["detector"]`` and ``request["regions"]``)
put the person detector in the first nvinferserver and the model in a second
one that runs on regions, not frames::

    -> nvinferserver  (person detector, full frame, every ``stride``-th batch)
      -> [people probe] (person boxes -> regions, as chachak crops them:
                         dsrunner/regions.py; attached as region objects)
      -> nvinferserver  (the model, PROCESS_MODE_CLIP_OBJECTS on the regions)
      -> [regions probe] (each region's boxes -> frame coordinates, merged
                          with chachak's NMS; attached as objects)
      -> nvtracker -> [record probe] -> fakesink, as above

``people_detect_first`` regions are the expanded person crops;
``people_gate_full`` has one region, the whole frame, when any person is found.
The header then names the ``pipeline`` and the ``detector`` engine.

The clip's file is the one ``videos/services/video_eval.py`` documents — header,
then one line per scored frame ``{"f", "t", "b": [[class, conf, cx, cy, w, h],
…]}`` — with ``"tid"`` added: per box, the NvSORT target id it was associated
with on that frame, or -1 (below the tracker's floor, a tentative target, …).
Only frames the model ran on are written, exactly as on the trainer path.

Why groups: nvstreammux batches *across sources*, never consecutive frames of
one source, so one clip per pipeline means batch 1 — the GPU mostly idle and
one decode session at a time. A group shares one resolution (clips are grouped
by width × height, so nothing is scaled differently from a clip run alone) and
is sorted by length, so slots seldom sit idle while the longest clip finishes.
A group runs on the *new* nvstreammux (``USE_NEW_NVSTREAMMUX``; the classic
one batches several frames of a fast source together and never finishes once
a source is at EOS with an infinite timeout): at most one frame per source per
batch, no fps throttling, and a minimum fps so low that it waits for every
clip still running. So batch k holds frame k of each, and ``interval`` — which
counts batches — lands on the same frames as for a clip alone. A group of one
keeps the classic muxer, as before. Frames off that grid are counted (``misaligned``) as a check.
NvSORT keeps its targets per source, and each group gets a fresh pipeline, so
no track spans two clips.

Progress goes to ``<output_dir>/progress.json`` (``videos_done`` lists a clip
only once its file is closed), which the HTTP service reports and Django reads.
SIGTERM stops after closing the current clip's file valid.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from dsrunner import build as ds_build
from dsrunner import regions

FORMAT_VERSION = 1
BOX_FIELDS = ["class", "conf", "cx", "cy", "w", "h"]
#: A clip whose pipeline produced no frame for this long is given up on.
STALL_S = 120
DEFAULT_TRACKER = Path(__file__).with_name("nvsort.yml")
TRACKER_LIB = "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so"
UNTRACKED = 0xFFFFFFFFFFFFFFFF

STOP_GRACE_S = 20   # after asking a pipeline to stop, before giving up on it
#: A worker past this much resident memory is replaced after its current group
#: (see :func:`worker`). The DeepStream process starts around 3.5 GB.
RECYCLE_MB = int(os.environ.get("DS_EVAL_RECYCLE_MB", "8000"))
RECYCLE_EXIT = 75

_stop = threading.Event()
_stop_file: Path | None = None


def _on_term(_sig, _frame):
    _stop.set()


def _stopping() -> bool:
    """Asked to stop: by the server's stop file (signals don't reach us while
    the main thread is inside GStreamer) or a signal."""
    if not _stop.is_set() and _stop_file is not None and _stop_file.exists():
        _stop.set()
    return _stop.is_set()


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def infer_config(path: Path, *, repo: str, model: str, stride: int, size: int,
                 letterbox: bool = False, custom_lib: str | None = None,
                 batch: int = 1, unique_id: int = 1,
                 on_regions_of: int | None = None) -> Path:
    """nvinferserver's config for one model: Triton in-process, RGB 0–255 frames
    fitted to the square input, raw output tensors attached as metadata
    (parsed by :class:`Parse`), the model on every ``stride``-th frame.

    Square models get the frame stretched to the input. Letterboxed ones get it
    fitted and padded bottom-right, and ``libnvds_chachka.so``'s custom processor
    feeds the engine the picture's size so it can repaint the padding.

    ``on_regions_of`` makes it a second stage: instead of whole frames it runs on
    every region object (class :data:`regions.REGION_CLASS`) that the element
    with that ``unique_id`` left on a frame. Each region is cropped out of the
    frame and stretched or letterboxed to the input exactly as a frame would be,
    and the output tensors are attached to that object. Regions only exist on
    frames the first stage ran on, so it follows the first stage's interval."""
    if on_regions_of is None:
        control = f"""input_control {{
  process_mode: PROCESS_MODE_FULL_FRAME
  interval: {stride - 1}
}}"""
    else:
        # async_mode off: it skips objects without a tracker id, and the tracker
        # runs after both stages. bbox_filter 1 px: never skip a region.
        control = f"""input_control {{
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
    if letterbox:
        aspect = """    tensor_name: "input_rgb255"
    maintain_aspect_ratio: 1
    symmetric_padding: 0"""
    else:
        aspect = "    maintain_aspect_ratio: 0"
    # Always loaded (not only for letterboxed models): libnvds_chachka.so's
    # custom processor marks each inferred frame (bInferDone), which the tracker
    # needs and nvinferserver leaves unset with raw tensor output. See
    # parser/nvdsinferserver_chachka_process.cpp.
    if not custom_lib:
        raise ValueError("infer_config needs custom_lib (libnvds_chachka.so)")
    extra = """    custom_process_funcion: "CreateInferServerCustomProcess"
"""
    lib = f"""  custom_lib {{
    path: "{custom_lib}"
  }}
"""
    # A second stage answers many regions per batch (8 clips x every person),
    # and its tensors stay attached until the batch reaches the sink: 4 output
    # buffers ran out and hung groups of 8 (#43, 2026-12-14).
    pool = 64 if on_regions_of is not None else 4
    text = f"""infer_config {{
  unique_id: {unique_id}
  gpu_ids: [0]
  max_batch_size: {batch}
  backend {{
    triton {{
      model_name: "{model}"
      version: -1
      model_repo {{
        root: "{repo}"
        strict_model_config: false
        log_level: 1
      }}
    }}
    output_mem_type: MEMORY_TYPE_CPU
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
    other {{}}
  }}
{lib}  extra {{
    copy_input_to_host_buffers: false
    output_buffer_pool_size: {pool}
{extra}  }}
}}
{control}
output_control {{
  output_tensor_meta: true
}}
"""
    path.write_text(text)
    return path


class _DLPack:
    """pyservicemaker's ``Tensor.__dlpack__`` wants ``stream`` positionally,
    which numpy 1.26's ``from_dlpack`` doesn't pass."""

    def __init__(self, tensor):
        self.tensor = tensor

    def __dlpack__(self, stream=None, **_kw):
        return self.tensor.__dlpack__(stream)

    def __dlpack_device__(self):
        return self.tensor.__dlpack_device__()


def _array(tensor):
    """A host tensor as a numpy copy (nvinferserver reuses its buffers)."""
    import numpy as np

    return np.array(np.from_dlpack(_DLPack(tensor)), copy=True)


class Clip:
    """State of the clip being scored: the boxes parsed on each inferred frame,
    waiting for their tracker ids, and the open file."""

    def __init__(self, video: dict, request: dict, classes: dict, tracker_meta: dict,
                 letterbox_size: int | None = None, stages: dict | None = None):
        """``letterbox_size``: the input size of a letterboxed model that sees
        whole frames (the model, or with ``stages`` the person detector).
        ``stages`` (a region pipeline, see :func:`main`): the detector's classes,
        person class id and floor, the region knobs, and the model's input size
        when it is letterboxed (it then sees each region letterboxed)."""
        self.video = video
        self.stages = stages
        #: Per inferred frame: the regions handed to the second stage.
        self.regions: dict[int, list] = {}
        self.regions_total = 0
        self.regions_inferred = 0
        self.fps = float(video.get("fps") or 25.0)
        self.width = int(video["width"])
        self.height = int(video["height"])
        # Model boxes are normalized to the network input; a letterboxed input
        # holds the frame in its top-left content_w × content_h, so the frame's
        # own normalized coordinates are those divided by the content fraction.
        self.box_scale = (1.0, 1.0)
        if letterbox_size:
            cw, ch = ds_build.letterbox_content(self.width, self.height, letterbox_size)
            self.box_scale = (letterbox_size / cw, letterbox_size / ch)
        self.floor = float(request["floor"])
        self.stride = int(request["stride"])
        self.classes = classes
        self.pending: dict[int, list] = {}
        self.frames = 0
        self.last_frame_at = time.monotonic()
        self.misaligned = 0
        self.errors: list[str] = []
        out = Path(request["output_dir"]) / f"{video['id']}.jsonl"
        self.path = out
        self.fh = out.open("w")
        header = {
            "kind": "header", "version": FORMAT_VERSION,
            "video_id": video["id"], "video_name": video.get("name") or "",
            "fps": self.fps, "width": self.width, "height": self.height,
            "frame_count": int(video.get("frame_count") or 0),
            "stride": self.stride, "floor": self.floor, "box_fields": BOX_FIELDS,
            "backend": "deepstream", "tracker": tracker_meta,
        }
        if stages:
            header["pipeline"] = stages["pipeline"]
            header["detector"] = stages.get("detector_name")
        self.fh.write(json.dumps(header) + "\n")

    @staticmethod
    def _tensors(layers: dict, floor: float):
        """The model's ``boxes`` (normalized xyxy), ``scores`` and ``labels`` above
        ``floor``, in descending score order."""
        import numpy as np

        boxes = _array(layers["boxes"]).reshape(-1, 4).astype(np.float64)
        scores = _array(layers["scores"]).reshape(-1).astype(np.float64)
        labels = _array(layers["labels"]).reshape(-1).astype(np.int64)
        keep = np.flatnonzero(scores >= floor)
        keep = keep[np.argsort(-scores[keep], kind="stable")]
        return boxes[keep], scores[keep], labels[keep]

    def parse(self, layers: dict, region: tuple | None = None) -> list:
        """``[[class, conf, cx, cy, w, h, class_id], …]`` above the floor,
        normalized to the frame. With ``region`` (``left, top, w, h`` in frame
        pixels) the tensors are a second stage's answer for that crop of the frame,
        lifted back into it as chachak's ``remap_local_preds_to_frame`` does."""
        import numpy as np

        boxes, scores, labels = self._tensors(layers, self.floor)
        if region is None:
            sx, sy = self.box_scale
        else:
            sx, sy = self.region_scale(region)
        boxes = np.clip(boxes * np.asarray([sx, sy, sx, sy]), 0.0, 1.0)
        if region is not None:
            left, top, rw, rh = region
            boxes = boxes * np.asarray([rw, rh, rw, rh]) + np.asarray([left, top, left, top])
            boxes = np.clip(boxes / np.asarray([self.width, self.height] * 2), 0.0, 1.0)
        out = []
        for box, score, label in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue
            cid = int(label)
            out.append([self.classes.get(str(cid), str(cid)), round(float(score), 4),
                        round(x1 + w / 2, 5), round(y1 + h / 2, 5), round(w, 5), round(h, 5),
                        cid])
        return out

    def region_scale(self, region: tuple) -> tuple[float, float]:
        """What turns the second stage's input-normalized boxes into
        region-normalized ones: 1 for a stretched input, the inverse of the
        picture's share of a letterboxed one (as :attr:`box_scale` for a frame)."""
        size = (self.stages or {}).get("model_letterbox_size")
        if not size:
            return 1.0, 1.0
        cw, ch = ds_build.letterbox_content(int(region[2]), int(region[3]), int(size))
        return size / max(cw, 1), size / max(ch, 1)

    def parse_people(self, layers: dict):
        """The person detector's boxes on this frame, ``(N, 4)`` xyxy in frame
        pixels: its person class at or above its own floor (chachak's ``Detector``)."""
        import numpy as np

        st = self.stages
        boxes, _scores, labels = self._tensors(layers, float(st["detector_floor"]))
        boxes = boxes[labels == int(st["person_id"])]
        sx, sy = self.box_scale
        boxes = np.clip(boxes * np.asarray([sx, sy, sx, sy]), 0.0, 1.0)
        return boxes * np.asarray([self.width, self.height] * 2)

    def write(self, f: int, boxes: list, tids: list) -> None:
        record = {"f": f, "t": round(f / self.fps, 4),
                  "b": [b[:6] for b in boxes], "tid": tids}
        self.fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.frames += 1
        self.last_frame_at = time.monotonic()

    def close(self) -> None:
        if not self.fh.closed:
            self.fh.close()


def _probe_error(clip, where: str) -> None:
    """Keep the first few probe tracebacks (as clip errors and in the log)
    rather than letting one kill the stream."""
    import traceback

    text = traceback.format_exc()
    if len(clip.errors) < 3:
        clip.errors.append(f"{where}: {text.strip().splitlines()[-1]}")
        print(f"[ds-eval] {where} probe failed:\n{text}", file=sys.stderr, flush=True)


def _operators(clips: list):
    """The two probes, for the clips of one group: ``clips[pad_index]`` is the
    clip on the muxer's sink pad ``pad_index``."""
    from pyservicemaker import BatchMetadataOperator

    class Parse(BatchMetadataOperator):
        """After nvinferserver: parse each inferred frame's tensors into boxes,
        keep them for :class:`Record`, and attach them as objects so NvSORT
        tracks them."""

        def handle_metadata(self, batch_meta):
            for frame in batch_meta.frame_items:
                clip = clips[int(frame.pad_index)]
                try:
                    self._handle(clip, batch_meta, frame)
                except Exception:  # noqa: BLE001 - raising here stalls the pipeline
                    _probe_error(clip, "parse")

        def _handle(self, clip, batch_meta, frame):
            tensors = list(frame.tensor_items)
            if not tensors:
                return  # a frame the model skipped (interval)
            boxes = []
            for user_meta in tensors:
                boxes.extend(clip.parse(user_meta.as_tensor_output().get_layers()))
            f = int(frame.frame_number)
            clip.pending[f] = boxes
            for b in boxes:
                obj = batch_meta.acquire_object_meta()
                obj.object_id = UNTRACKED  # the pool's default is 0, a valid track id
                obj.class_id = b[6]
                obj.confidence = b[1]
                obj.unique_component_id = 1
                obj.rect_params.left = (b[2] - b[4] / 2) * clip.width
                obj.rect_params.top = (b[3] - b[5] / 2) * clip.height
                obj.rect_params.width = b[4] * clip.width
                obj.rect_params.height = b[5] * clip.height
                frame.append(obj)

    class Record(BatchMetadataOperator):
        """After nvtracker: the tracker id of each box parsed on this frame —
        matched by class and confidence, which the tracker carries through
        unchanged — then the frame's line."""

        def handle_metadata(self, batch_meta):
            for frame in batch_meta.frame_items:
                clip = clips[int(frame.pad_index)]
                try:
                    self._handle(clip, frame)
                except Exception:  # noqa: BLE001 - raising here stalls the pipeline
                    _probe_error(clip, "record")

        def _handle(self, clip, frame):
            f = int(frame.frame_number)
            boxes = clip.pending.pop(f, None)
            if boxes is None:
                clip.last_frame_at = time.monotonic()
                return
            ids: dict = {}
            for obj in frame.object_items:
                oid = int(obj.object_id)
                if oid == UNTRACKED:
                    continue
                ids.setdefault((int(obj.class_id), round(float(obj.confidence), 4)), oid)
            tids = [ids.pop((b[6], b[1]), -1) for b in boxes]
            if f % clip.stride:
                clip.misaligned += 1
            clip.write(f, boxes, tids)

    return Parse(), Record()


def _region_operators(clips: list):
    """The probes between the two stages of a region pipeline (``people_detect_first``,
    ``people_gate_full``), for the clips of one group.

    ``People`` (after the detector) turns each inferred frame's person boxes into
    regions (:mod:`dsrunner.regions`) and attaches them as objects of class
    :data:`regions.REGION_CLASS` for the second stage. A region carries
    confidence 0, below the tracker's ``minDetectorConfidence``, so NvSORT never
    starts a track on one. ``Model`` (after the second stage) lifts each region's
    answer into the frame, merges the frame's answers with chachak's NMS, and
    attaches the result as objects for the tracker, exactly as :class:`Parse`
    does for a whole-frame model. A frame the detector ran on is a scored frame
    even with no person on it, so it is written with no boxes."""
    from pyservicemaker import BatchMetadataOperator

    class People(BatchMetadataOperator):
        def handle_metadata(self, batch_meta):
            for frame in batch_meta.frame_items:
                clip = clips[int(frame.pad_index)]
                try:
                    self._handle(clip, batch_meta, frame)
                except Exception:  # noqa: BLE001 - raising here stalls the pipeline
                    _probe_error(clip, "people")

        def _handle(self, clip, batch_meta, frame):
            tensors = list(frame.tensor_items)
            if not tensors:
                return  # a frame the detector skipped (interval)
            import numpy as np

            people = [clip.parse_people(m.as_tensor_output().get_layers()) for m in tensors]
            boxes = np.concatenate(people) if people else np.zeros((0, 4))
            st = clip.stages
            found = regions.regions_for(st["pipeline"], boxes, clip.width, clip.height,
                                        st["regions"])
            clip.regions[int(frame.frame_number)] = found
            clip.regions_total += len(found)
            for left, top, w, h in found:
                obj = batch_meta.acquire_object_meta()
                obj.object_id = UNTRACKED
                obj.class_id = regions.REGION_CLASS
                obj.confidence = 0.0
                obj.unique_component_id = 1
                obj.rect_params.left = float(left)
                obj.rect_params.top = float(top)
                obj.rect_params.width = float(w)
                obj.rect_params.height = float(h)
                frame.append(obj)

    class Model(BatchMetadataOperator):
        def handle_metadata(self, batch_meta):
            for frame in batch_meta.frame_items:
                clip = clips[int(frame.pad_index)]
                try:
                    self._handle(clip, batch_meta, frame)
                except Exception:  # noqa: BLE001 - raising here stalls the pipeline
                    _probe_error(clip, "regions")

        def _handle(self, clip, batch_meta, frame):
            f = int(frame.frame_number)
            if clip.regions.pop(f, None) is None:
                return  # not a frame the detector ran on
            boxes = []
            for obj in frame.object_items:
                if (int(obj.unique_component_id) != 1
                        or int(obj.class_id) != regions.REGION_CLASS):
                    continue
                tensors = list(obj.tensor_items)
                if tensors:
                    clip.regions_inferred += 1
                r = obj.rect_params
                region = (int(round(r.left)), int(round(r.top)),
                          int(round(r.width)), int(round(r.height)))
                for user_meta in tensors:
                    boxes.extend(clip.parse(user_meta.as_tensor_output().get_layers(),
                                            region=region))
            boxes = regions.merge(boxes, clip.width, clip.height,
                                  float(clip.stages["merge_nms_iou"]))
            clip.pending[f] = boxes
            for b in boxes:
                obj = batch_meta.acquire_object_meta()
                obj.object_id = UNTRACKED
                obj.class_id = b[6]
                obj.confidence = b[1]
                obj.unique_component_id = 2
                obj.rect_params.left = (b[2] - b[4] / 2) * clip.width
                obj.rect_params.top = (b[3] - b[5] / 2) * clip.height
                obj.rect_params.width = b[4] * clip.width
                obj.rect_params.height = b[5] * clip.height
                frame.append(obj)

    return People(), Model()


def mux_config(path: Path, sources: int) -> Path:
    """The new nvstreammux's config for a group of ``sources`` clips. Its min fps
    is how long it waits for a source's next frame before batching without it:
    it never does while a source is decoding (frames come milliseconds apart),
    and it is also what it waits after a source's last frame, so it is short."""
    wait_ms = max(1, int(MUX_WAIT_S * 1000))
    text = (f"[property]\nalgorithm-type=1\nbatch-size={sources}\nmax-fps-control=0\n"
            f"overall-max-fps-n=1000\noverall-max-fps-d=1\n"
            f"overall-min-fps-n=1000\noverall-min-fps-d={wait_ms}\n"
            f"max-same-source-frames=1\n")
    for i in range(sources):
        text += (f"\n[source-config-{i}]\nmax-fps-n=1000\nmax-fps-d=1\n"
                 f"min-fps-n=1000\nmin-fps-d={wait_ms}\npriority=0\n"
                 f"max-num-frames-per-batch=1\n")
    path.write_text(text)
    return path


#: How long the new muxer waits for a source's next frame before batching
#: without it (its min fps, inverted), and so after each clip's last frame.
#: Measured on 8 short 1080p clips (2026-12-09): 0.5 s already let a slow first
#: frame fall out of step; 1 s and 2 s kept every clip on the stride grid.
MUX_WAIT_S = float(os.environ.get("DS_MUX_WAIT_S", "2"))


def run_group(videos: list, request: dict, infer_cfg: Path, tracker_cfg: Path,
              classes: dict, tracker_meta: dict, on_hang=lambda results: None,
              letterbox_size: int | None = None, stages: dict | None = None,
              region_cfg: Path | None = None) -> list:
    """Score ``videos`` (one resolution) together in one pipeline. Returns one
    ``{"frames", "errors", "misaligned"}`` per clip, in order, plus the group's
    ``wall_s`` on each.

    With ``stages`` (a region pipeline) ``infer_cfg`` is the person detector's
    config and ``region_cfg`` the model's, run as a second stage on the regions
    (see :func:`_region_operators`); each clip's result then also counts its
    ``regions`` and how many of them the model answered (``regions_inferred``)."""
    from pyservicemaker import Pipeline, Probe

    clips = [Clip(v, request, classes, tracker_meta, letterbox_size, stages) for v in videos]
    width, height = clips[0].width, clips[0].height
    parse, record = _operators(clips)
    if stages:
        parse, model = _region_operators(clips)
    errors: list = []

    def on_message(message):
        text = str(message)
        if "rror" in text:
            errors.append(text[:500])

    pipeline = Pipeline(f"ds-eval-{videos[0]['id']}")
    for i, video in enumerate(videos):
        uri = "file://" + str(Path(video["path"]).resolve())
        pipeline = pipeline.add("nvurisrcbin", f"src{i}", {"uri": uri})
    if os.environ.get("USE_NEW_NVSTREAMMUX") == "yes":  # set for the whole process
        mux = {"batch-size": len(videos),
               "config-file-path": str(mux_config(infer_cfg.with_name("mux.txt"), len(videos)))}
    else:
        mux = {"batch-size": 1, "width": width, "height": height,
               "batched-push-timeout": 40000, "live-source": 0}
    pipeline = (
        pipeline
        .add("nvstreammux", "mux", mux)
        .add("nvinferserver", "infer", {"config-file-path": str(infer_cfg)})
    )
    if stages:
        pipeline = pipeline.add("nvinferserver", "infer2", {"config-file-path": str(region_cfg)})
    pipeline = (
        pipeline
        .add("nvtracker", "tracker", {"ll-lib-file": TRACKER_LIB,
                                      "ll-config-file": str(tracker_cfg),
                                      "tracker-width": 640, "tracker-height": 384})
        .add("fakesink", "sink", {"sync": 0, "async": 0})
    )
    # Linked in order, so source i lands on the muxer's sink_i (frame.pad_index).
    for i in range(len(videos)):
        pipeline = pipeline.link((f"src{i}", "mux"), ("", "sink_%u"))
    chain = ["mux", "infer", *(["infer2"] if stages else []), "tracker", "sink"]
    pipeline = (
        pipeline.link(*chain)
        .attach("infer", Probe("parse", parse))
        .attach("tracker", Probe("record", record))
    )
    if stages:
        pipeline = pipeline.attach("infer2", Probe("regions", model))
    done = threading.Event()

    def results(wall_s=None):
        """Per clip. A bus error naming a source element (``src3``) is that
        clip's; one naming none is every clip's that produced no frame (one
        that did evidently ran)."""
        out = []
        for i, c in enumerate(clips):
            mine = [e for e in errors if f"src{i}" in e]
            orphan = [e for e in errors
                      if not any(f"src{j}" in e for j in range(len(clips)))]
            result = {"frames": c.frames,
                      "errors": mine + c.errors + (orphan if not c.frames or len(clips) == 1 else []),
                      "misaligned": c.misaligned, "wall_s": wall_s}
            if stages:
                result.update(regions=c.regions_total, regions_inferred=c.regions_inferred)
            out.append(result)
        return out

    def watchdog():
        while not done.wait(1.0):
            stopping = _stopping()
            last = max(c.last_frame_at for c in clips)
            if stopping or time.monotonic() - last > STALL_S:
                if not stopping:
                    errors.append(f"no frame for {STALL_S} s; gave up on the group")
                threading.Thread(target=pipeline.stop, daemon=True).start()
                if not done.wait(STOP_GRACE_S):
                    # GStreamer won't come back: keep what the clips wrote and leave.
                    for c in clips:
                        c.close()
                    on_hang(results())
                    os._exit(0 if stopping else 3)
                return

    started = time.monotonic()
    guard = threading.Thread(target=watchdog, daemon=True)
    guard.start()
    try:
        pipeline.start(on_message).wait()
    finally:
        done.set()
        for c in clips:
            c.close()
    return results(round(time.monotonic() - started, 2))


def groups(videos: list, size: int) -> list:
    """``videos`` in groups of at most ``size`` sharing one resolution, each
    group's clips of similar length (sorted by frame count, longest first, so
    the long clips start early and the tail is short ones)."""
    by_res: dict = {}
    for video in videos:
        by_res.setdefault((int(video["width"]), int(video["height"])), []).append(video)
    out = []
    for members in by_res.values():
        members.sort(key=lambda v: -int(v.get("frame_count") or 0))
        out += [members[i:i + size] for i in range(0, len(members), size)]
    out.sort(key=lambda g: -int(g[0].get("frame_count") or 0))
    return out


def main(request_path: str) -> int:
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    request = json.loads(Path(request_path).read_text())
    out = Path(request["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    work = out / ".ds"
    work.mkdir(exist_ok=True)
    global _stop_file
    _stop_file = work / "stop"
    progress_path = out / "progress.json"
    progress = {"stage": "building", "videos_done": [], "frames_processed": 0,
                "errors_count": 0, "clip_errors": {}, "current": None}
    _write_json(progress_path, progress)

    model = request["model"]
    repo = model.get("repo") or os.environ.get("DS_TRITON_REPO", "/app/data/triton/model_repository")
    meta = ds_build.build(model["onnx_path"], repo, model["name"],
                          max_batch=int(model.get("max_batch") or 8),
                          precision=model.get("precision") or "auto")
    classes = meta["classes"]
    stride = max(1, int(request["stride"]))
    size = int(meta["input"]["size"])
    letterbox = meta["input"].get("mode") == "letterbox"
    max_batch = int(meta.get("max_batch") or 1)

    pipeline_name = request.get("pipeline") or "raw"
    stages = None
    det_meta = None
    if pipeline_name in regions.PIPELINES:
        det = request.get("detector") or {}
        if not det.get("onnx_path") or not det.get("name"):
            raise SystemExit(f"pipeline {pipeline_name!r} needs a detector (name, onnx_path)")
        det_meta = ds_build.build(det["onnx_path"], det.get("repo") or repo, det["name"],
                                  max_batch=int(det.get("max_batch") or 8),
                                  precision=det.get("precision") or "auto")
        det_classes = det_meta["classes"]
        person_name = det.get("person_class") or "person"
        person_id = next((int(k) for k, v in det_classes.items() if v == person_name), None)
        if person_id is None:
            if len(det_classes) != 1:
                raise SystemExit(f"the detector has no {person_name!r} class: {det_classes}")
            person_id = int(next(iter(det_classes)))
        cfg = request.get("regions") or {}
        stages = {
            "pipeline": pipeline_name,
            "detector_name": det_meta["name"],
            "detector_floor": float(det.get("score_threshold", 0.5)),
            "person_id": person_id,
            "regions": {k: cfg.get(k) for k in
                        ("expand_ratio", "min_box_size", "min_person_box_area")},
            "merge_nms_iou": float(cfg.get("merge_nms_iou") or 0.5),
            "model_letterbox_size": size if letterbox else None,
        }
    # The model that sees whole frames: the model, or the detector before it.
    frame_meta = det_meta or meta
    frame_size = int(frame_meta["input"]["size"])
    frame_letterbox = frame_meta["input"].get("mode") == "letterbox"
    from dsrunner.bundle import compile_parser
    custom_lib = str(compile_parser(Path(repo).parent / "parsers"))
    frame_batch = int(frame_meta.get("max_batch") or 1)
    group_size = max(1, min(int(request.get("group") or 8), frame_batch))
    if group_size > 1:
        # Read when GStreamer loads the plugin, so before the first pipeline.
        os.environ["USE_NEW_NVSTREAMMUX"] = "yes"
    frame_model = det_meta["name"] if det_meta else model["name"]
    infer_cfg = infer_config(work / "infer.txt", repo=repo, model=frame_model,
                             stride=stride, size=frame_size, letterbox=frame_letterbox,
                             custom_lib=custom_lib, batch=group_size)
    infer_cfg_1 = infer_config(work / "infer1.txt", repo=repo, model=frame_model,
                               stride=stride, size=frame_size, letterbox=frame_letterbox,
                               custom_lib=custom_lib, batch=1)
    region_cfg = None
    if stages:
        # The model on the regions: batched over a frame's regions, up to its engine.
        region_cfg = infer_config(work / "regions.txt", repo=repo, model=model["name"],
                                  stride=stride, size=size, letterbox=letterbox,
                                  custom_lib=custom_lib, batch=max_batch, unique_id=2,
                                  on_regions_of=1)
    tracker = request.get("tracker") or {}
    tracker_cfg = work / "tracker.yml"
    tracker_text = tracker.get("yaml") or DEFAULT_TRACKER.read_text()
    tracker_cfg.write_text(tracker_text)
    import hashlib
    tracker_meta = {"name": tracker.get("name") or "nvsort",
                    "sha1": hashlib.sha1(tracker_text.encode()).hexdigest()[:12]}

    progress.update(stage="running", model=meta["name"], precision=meta.get("precision"))
    progress["group"] = group_size
    progress["pipeline"] = pipeline_name
    if det_meta:
        progress.update(detector=det_meta["name"], detector_precision=det_meta.get("precision"),
                        regions=0, regions_inferred=0)
    _write_json(progress_path, progress)

    all_groups = groups(request["videos"], group_size)
    spec = {"request": str(Path(request_path).resolve()), "stop_file": str(_stop_file),
            "infer": str(infer_cfg), "infer1": str(infer_cfg_1), "tracker": str(tracker_cfg),
            "classes": classes, "tracker_meta": tracker_meta,
            "letterbox_size": frame_size if frame_letterbox else None,
            "stages": stages, "regions": str(region_cfg) if region_cfg else None}
    spec_path = work / "worker.json"
    lines_path = work / "worker.jsonl"
    total_frames = 0
    started = time.monotonic()
    done = 0          # groups finished, over every worker
    workers = 0
    while done < len(all_groups) and not _stopping():
        base = done
        spec["groups"] = all_groups[base:]
        _write_json(spec_path, spec)
        lines_path.unlink(missing_ok=True)
        lines_path.touch()
        workers += 1
        if workers > 1:
            print(f"[ds-eval] worker {workers} from group {base + 1} of {len(all_groups)}",
                  flush=True)
        # Inherits stdout/stderr, so its output lands in eval.log as before.
        proc = subprocess.Popen([sys.executable, "-m", "dsrunner.evaluate", "--worker",
                                 str(spec_path)], cwd=os.getcwd())
        hung = None
        hung_at = hung_results = None
        forwarded = False
        with lines_path.open("rb") as fh:
            while True:
                code = proc.poll()
                for line in fh.readlines():
                    if not line.endswith(b"\n"):
                        fh.seek(-len(line), os.SEEK_CUR)  # half-written: read it next time
                        break
                    msg = json.loads(line)
                    group = all_groups[base + msg["i"]]
                    if "start" in msg:
                        progress["current"] = [v["id"] for v in group]
                        _write_json(progress_path, progress)
                        continue
                    results = msg["results"]
                    for video, result in zip(group, results):
                        key = str(video["id"])
                        total_frames += result["frames"]
                        progress["frames_processed"] += result["frames"]
                        if result["errors"]:
                            progress["clip_errors"][key] = result["errors"][-3:]
                        if result["misaligned"]:
                            progress["clip_errors"].setdefault(key, []).append(
                                f"{result['misaligned']} inferred frame(s) off the stride grid")
                        if "regions" in result:
                            progress["regions"] += result["regions"]
                            progress["regions_inferred"] += result["regions_inferred"]
                            missed = result["regions"] - result["regions_inferred"]
                            if missed:
                                progress["clip_errors"].setdefault(key, []).append(
                                    f"{missed} of {result['regions']} person region(s) got "
                                    f"no answer from the model")
                    if msg.get("hung"):
                        hung, hung_at, hung_results = group, base + msg["i"], results
                    elif not msg.get("stopped"):
                        for video, result in zip(group, results):
                            if result["frames"] or not result["errors"]:
                                progress["videos_done"].append(video["id"])
                        done = base + msg["i"] + 1
                        wall = results[0]["wall_s"] if results else None
                        print(f"[ds-eval] group of {len(group)} ({group[0]['width']}x"
                              f"{group[0]['height']}): {sum(r['frames'] for r in results)} "
                              f"frames in {wall} s", flush=True)
                    progress["fps"] = round(
                        total_frames / max(1e-6, time.monotonic() - started), 1)
                    progress["current"] = None
                    _write_json(progress_path, progress)
                if code is not None:
                    break
                if _stopping() and not forwarded:
                    forwarded = True  # it watches the stop file too
                    proc.send_signal(signal.SIGTERM)
                time.sleep(0.5)
        if hung is not None and not _stopping():
            # A group that hangs is scored again one clip at a time, right after
            # where it stood: a clip that hangs a group of 8 runs on its own (seen
            # 2026-12-14 on the person pipeline: clip 1783 hung its group twice and
            # scored in 33 s alone). A clip that hangs alone too is skipped, with
            # an error, rather than failing the whole eval.
            for video, result in zip(hung, hung_results or []):
                total_frames -= result["frames"]
                progress["frames_processed"] -= result["frames"]
                if "regions" in result:
                    progress["regions"] -= result["regions"]
                    progress["regions_inferred"] -= result["regions_inferred"]
            if len(hung) > 1:
                for video in hung:
                    progress["clip_errors"].pop(str(video["id"]), None)
                all_groups[hung_at + 1:hung_at + 1] = [[video] for video in hung]
                print(f"[ds-eval] group {[v['id'] for v in hung]} hung; scoring its clips "
                      f"one at a time", flush=True)
            else:
                key = str(hung[0]["id"])
                progress["clip_errors"][key] = ["the pipeline hung on this clip, also on "
                                                "its own; not scored"]
                (Path(request["output_dir"]) / f"{key}.jsonl").unlink(missing_ok=True)
                print(f"[ds-eval] clip {key} hung on its own too; skipped", flush=True)
            done = hung_at + 1
            progress["current"] = None
            _write_json(progress_path, progress)
            continue
        if hung is not None:
            for video in hung:
                progress["clip_errors"].setdefault(str(video["id"]), ["pipeline hung"])
            progress["stage"] = "stopped" if _stopping() else "error"
            progress["error"] = (f"clips {[v['id'] for v in hung]}: the pipeline hung "
                                 f"and was abandoned")
            progress["current"] = None
            _write_json(progress_path, progress)
            return 0 if _stopping() else 3
        if code == RECYCLE_EXIT:
            continue
        if code != 0:
            current = [v["id"] for v in all_groups[done]] if done < len(all_groups) else []
            progress["stage"] = "error"
            progress["error"] = f"the worker exited with code {code} on clips {current}"
            progress["current"] = None
            _write_json(progress_path, progress)
            print(f"[ds-eval] {progress['error']}", flush=True)
            return 1
        if done < len(all_groups) and not _stopping():
            progress["stage"] = "error"
            progress["error"] = "the worker finished early"
            _write_json(progress_path, progress)
            return 1
    progress["stage"] = "stopped" if _stopping() else "done"
    progress["current"] = None
    _write_json(progress_path, progress)
    return 0


def _rss_mb() -> int:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    return 0


def worker(spec_path: str) -> int:
    """Run the groups in ``spec["groups"]`` in order, one pipeline each, and
    report each on ``worker.jsonl`` next to the spec (``{"i", "start"}`` as one
    begins, ``{"i", "results", "hung"?, "stopped"?}`` when it ends). Every pipeline
    leaves memory behind in-process (40–350 MB a group, measured on run 40,
    2026-12-11; 125 groups took run 39 to 18 GB and the host's OOM killer), so
    past ``RECYCLE_MB`` of resident memory it exits with ``RECYCLE_EXIT`` after a
    group and :func:`main` starts a fresh worker on the rest."""
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    try:  # die with the runner: a worker it can't see would hold the GPU unseen
        import ctypes
        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass
    if os.getppid() == 1:
        return 1
    spec = json.loads(Path(spec_path).read_text())
    request = json.loads(Path(spec["request"]).read_text())
    global _stop_file
    _stop_file = Path(spec["stop_file"])
    infer_cfg, infer_cfg_1 = Path(spec["infer"]), Path(spec["infer1"])
    tracker_cfg = Path(spec["tracker"])
    classes, tracker_meta = spec["classes"], spec["tracker_meta"]
    letterbox_size = spec["letterbox_size"]
    stages = spec.get("stages")
    region_cfg = Path(spec["regions"]) if spec.get("regions") else None
    todo = spec["groups"]
    with Path(spec_path).with_name("worker.jsonl").open("a") as fh:
        def emit(**msg):
            fh.write(json.dumps(msg) + "\n")
            fh.flush()

        for i, group in enumerate(todo):
            if _stopping():
                return 0
            emit(i=i, start=True)
            results = run_group(group, request, infer_cfg, tracker_cfg, classes, tracker_meta,
                                lambda results, i=i: emit(i=i, results=results, hung=True),
                                letterbox_size=letterbox_size, stages=stages,
                                region_cfg=region_cfg)
            if len(group) > 1 and not _stop.is_set():
                # A clip that fell out of step scored frames off the stride grid:
                # score it again on its own (classic muxer, batch 1), as before
                # groups existed. Rare; it costs that clip's time once more.
                for j, (video, result) in enumerate(zip(group, results)):
                    if result["misaligned"] and not _stopping():
                        print(f"[ds-eval] clip {video['id']}: {result['misaligned']} frame(s) "
                              f"off the stride grid in its group; scoring it alone", flush=True)
                        results[j] = run_group(
                            [video], request, infer_cfg_1, tracker_cfg, classes, tracker_meta,
                            lambda results, i=i: emit(i=i, results=results, hung=True),
                            letterbox_size=letterbox_size, stages=stages,
                            region_cfg=region_cfg)[0]
            emit(i=i, results=results, stopped=_stop.is_set())
            rss = _rss_mb()
            if i + 1 < len(todo) and rss > RECYCLE_MB and not _stopping():
                print(f"[ds-eval] worker at {rss} MB after {i + 1} group(s); "
                      f"recycling it", flush=True)
                return RECYCLE_EXIT
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        sys.exit(worker(sys.argv[2]))
    sys.exit(main(sys.argv[1]))
