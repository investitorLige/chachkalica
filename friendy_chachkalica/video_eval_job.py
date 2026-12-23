"""Score a model over video clips as ONE job — the frame loop of a Django video eval.

On the Django box a video eval (``chachkalica/videos/services/video_eval.py``) walks
each clip itself and asks the trainer's ``/predict_image`` about every scored frame.
On a build node that would ship every frame over the network, so the node runs this
instead: the same loop, in-process, writing the same files. Django pulls them back
and computes its per-clip summaries from them exactly as it does for a local run.

    python video_eval_job.py <request.yaml>

The request::

    output_dir: /app/data/video_evals/<run pk>
    payload: {...}            # the /predict_image request, minus image_path
    stride: 1
    batch_size: 16            # frames per model call (optional)
    floor: 0.05
    format_version: 1
    box_fields: [class, conf, cx, cy, w, h]
    max_consecutive_errors: 5
    videos: [{id: 3, name: clip.mp4, path: /app/data/videos/clip.mp4}, ...]

Writes ``<output_dir>/<video id>.jsonl`` in the format documented at the top of
``video_eval.py`` and keeps ``<output_dir>/progress.json`` current. SIGTERM (the
service's stop) ends the run after the batch in hand, files closed and valid.

Throughput: a reader thread walks the streams, a small thread pool turns each
scored frame into model-ready pixels (JPEG round-trip in memory — see
:func:`_prepare`) and the brightness/contrast measure, and the main thread
feeds the GPU ``batch_size`` frames per call. Records are written in frame
order exactly as the one-frame-at-a-time loop wrote them.

Keep the record format and the brightness/contrast measure in lockstep with
``video_eval.py`` and ``fleet/services/measures.py`` — a remote run must produce
files a local run could have produced.
"""

from __future__ import annotations

import json
import math
import os
import queue
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import yaml

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

#: Same defaults as service.PredictImageRequest, so a payload that leaves a knob
#: out means what it means on /predict_image.
PREDICT_DEFAULTS = {
    "pipeline": "raw",
    "detector_checkpoint": None,
    "detector_expand_ratio": None,
    "detector_min_box_size": None,
    "detector_min_person_box_area": None,
    "tile_size_px": None,
    "tile_width_pct": None,
    "tile_height_pct": None,
    "overlap": None,
    "merge_nms_iou": None,
    "chain": None,
    "score_threshold": 0.05,
    "device": "auto",
}

PROGRESS_EVERY = 10
#: Frames per model call when the request does not say. Django sends its own.
DEFAULT_BATCH = 16
SAMPLE_PIXELS = 1_000_000  # fleet/services/measures.py

_stop = False


def _on_term(signum, frame):  # noqa: ARG001
    global _stop
    _stop = True


def measure_gray(image) -> dict | None:
    """Brightness/contrast of a luma frame — fleet.services.measures.measure_gray."""
    import cv2
    import numpy as np

    if image is None or image.size == 0:
        return None
    stride = max(1, int(math.sqrt(image.size / SAMPLE_PIXELS)))
    sample = image[::stride, ::stride]
    histogram = cv2.calcHist([sample], [0], None, [256], [0, 256]).ravel()
    total = float(histogram.sum())
    if total <= 0:
        return None
    levels = np.arange(256, dtype=np.float64)
    mean = float((histogram * levels).sum() / total)
    cumulative = np.cumsum(histogram) / total
    low = float(np.searchsorted(cumulative, 0.05))
    high = float(np.searchsorted(cumulative, 0.95))
    return {"brightness": round(mean, 3), "contrast": round(high - low, 3)}


def _compact_box(box: dict) -> list:
    return [
        box.get("class_name", "?"),
        round(float(box.get("confidence", 0.0)), 4),
        round(float(box["cx"]), 5), round(float(box["cy"]), 5),
        round(float(box["w"]), 5), round(float(box["h"]), 5),
    ]


def _workers() -> int:
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        cpus = os.cpu_count() or 2
    return max(2, min(8, cpus - 1))


def frame_stream(videos, stride: int, prepare, stop: threading.Event, *,
                 workers: int, depth: int):
    """Walk every clip on a reader thread; yield its events in order.

    Yields ``("open", video, meta)``, then ``("frame", video, index, future)``
    per scored frame — ``future`` resolves to ``prepare(frame)``, run on a pool
    of ``workers`` threads — then ``("close", video)``. Decoding the stream,
    preparing frames and the caller's GPU work all overlap; at most ``depth``
    events wait unconsumed. Set ``stop`` to end the walk early (the generator
    must then be closed or drained). A reader failure is re-raised here.
    """
    import cv2

    events: queue.Queue = queue.Queue(maxsize=depth)
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="frame")
    done = object()

    def put(item) -> bool:
        while not stop.is_set():
            try:
                events.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def read() -> None:
        try:
            for video in videos:
                if stop.is_set():
                    return
                capture = cv2.VideoCapture(str(video["path"]))
                if not capture.isOpened():
                    raise RuntimeError(f"Could not open video: {video['path']}")
                try:
                    meta = {
                        "fps": float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0,
                        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                        "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
                    }
                    if not put(("open", video, meta)):
                        return
                    index = -1
                    # grab() every frame, retrieve() only the scored ones.
                    while not stop.is_set() and capture.grab():
                        index += 1
                        if index % stride:
                            continue
                        ok, frame = capture.retrieve()
                        if not ok:
                            break
                        if not put(("frame", video, index, pool.submit(prepare, frame))):
                            return
                finally:
                    capture.release()
                if not put(("close", video)):
                    return
        except BaseException as exc:  # noqa: BLE001 - handed to the consumer
            put(("fatal", exc))
        finally:
            put(done)

    reader = threading.Thread(target=read, name="video-reader", daemon=True)
    reader.start()
    try:
        while True:
            try:
                item = events.get(timeout=0.5)
            except queue.Empty:
                if not reader.is_alive() and events.empty():
                    return
                continue
            if item is done:
                return
            if item[0] == "fatal":
                raise item[1]
            yield item
    finally:
        stop.set()
        reader.join(timeout=10)
        pool.shutdown(wait=False, cancel_futures=True)


def _prepare(frame):
    """One BGR frame -> ``(RGB array, brightness/contrast)``, on a pool thread.

    The frame goes through a JPEG *in memory* — the same encoder and default
    quality ``cv2.imwrite`` used when this wrote ``.frame.jpg``, decoded by the
    same PIL path ``_load_image_tensor`` reads that file with — so the model
    sees exactly the pixels it always has, and the Django-side loop (which still
    hands the trainer files) sees them too.
    """
    import cv2

    from chachak.preview import decode_rgb

    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return (decode_rgb(encoded.tobytes()),
            measure_gray(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))


def main(request_path: str) -> int:
    from chachak._friendy import resolve_device
    from chachak.preview import array_to_tensor, predict_many
    from predict_worker import _build_predict_runtime

    signal.signal(signal.SIGTERM, _on_term)
    request = yaml.safe_load(Path(request_path).read_text())
    out = Path(request["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    progress_path = out / "progress.json"
    stride = max(1, int(request.get("stride") or 1))
    max_errors = int(request.get("max_consecutive_errors") or 5)
    batch_size = max(1, int(request.get("batch_size") or DEFAULT_BATCH))
    workers = _workers()

    req = SimpleNamespace(**{**PREDICT_DEFAULTS, **(request.get("payload") or {})})
    device = resolve_device(req.device)
    entry = _build_predict_runtime(req, device)
    print(f"[video-eval] model loaded: {req.model_checkpoint} ({req.pipeline}) on {device}; "
          f"batch {batch_size}, {workers} frame threads", flush=True)

    state = {"frames_processed": 0, "errors_count": 0, "videos_done": [],
             "current_video": None, "cancelled": False, "finished": False}

    def save_progress() -> None:
        tmp = progress_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(progress_path)

    consecutive = 0

    def infer(arrays: list) -> list:
        tensors = [array_to_tensor(a, device) for a in arrays]
        return predict_many(entry["kind"], entry["obj"], entry["info"], tensors,
                            req.score_threshold)

    def flush(fh, fps: float, pending: list) -> None:
        """Score ``pending`` [(index, future)] as one batch and write its records.

        A failed batch is retried a frame at a time, so one bad frame costs
        itself, not its neighbours; the consecutive-error rule counts frames."""
        nonlocal consecutive
        if not pending:
            return
        prepared: list = []
        for index, future in pending:
            try:
                prepared.append(future.result())
            except Exception as exc:  # noqa: BLE001
                prepared.append(exc)
        good = [i for i, p in enumerate(prepared) if not isinstance(p, Exception)]
        answers: dict = {}
        try:
            for i, boxes in zip(good, infer([prepared[i][0] for i in good])):
                answers[i] = boxes
        except Exception:  # noqa: BLE001 - fall back to one frame at a time
            for i in good:
                try:
                    answers[i] = infer([prepared[i][0]])[0]
                except Exception as exc:  # noqa: BLE001
                    answers[i] = exc
        for i, (index, _future) in enumerate(pending):
            record = {"f": index, "t": round(index / fps, 4)}
            answer = prepared[i] if isinstance(prepared[i], Exception) else answers[i]
            if isinstance(answer, Exception):
                consecutive += 1
                state["errors_count"] += 1
                record["error"] = f"{type(answer).__name__}: {answer}"
                if consecutive >= max_errors:
                    raise RuntimeError(
                        f"{consecutive} frames in a row failed — giving up. "
                        f"Last error: {answer}") from answer
            else:
                consecutive = 0
                record["b"] = [_compact_box(b) for b in answer or []]
                measured = prepared[i][1]
                if measured:
                    record["brightness"] = measured["brightness"]
                    record["contrast"] = measured["contrast"]
            fh.write(json.dumps(record, separators=(",", ":")) + "\n")
            state["frames_processed"] += 1
            if state["frames_processed"] % PROGRESS_EVERY == 0:
                save_progress()

    stop = threading.Event()
    stream = frame_stream(request.get("videos") or [], stride, _prepare, stop,
                          workers=workers, depth=batch_size * 4)
    fh = None
    fps = 25.0
    pending: list = []
    started = time.perf_counter()
    try:
        for event in stream:
            if _stop:
                break
            kind, video = event[0], event[1]
            if kind == "open":
                meta = event[2]
                fps = meta["fps"]
                state["current_video"] = video["id"]
                header = {
                    "kind": "header",
                    "version": request.get("format_version", 1),
                    "video_id": video["id"],
                    "video_name": video["name"],
                    **meta,
                    "stride": stride,
                    "floor": request.get("floor"),
                    "box_fields": request.get("box_fields")
                    or ["class", "conf", "cx", "cy", "w", "h"],
                }
                fh = (out / f"{video['id']}.jsonl").open("w")
                fh.write(json.dumps(header) + "\n")
            elif kind == "frame":
                pending.append((event[2], event[3]))
                if len(pending) >= batch_size:
                    flush(fh, fps, pending)
                    pending = []
            elif kind == "close":
                flush(fh, fps, pending)
                pending = []
                fh.close()
                fh = None
                state["videos_done"].append(video["id"])
                save_progress()
        if fh is not None:
            # Stopped mid-clip: score what is already decoded, close it valid.
            flush(fh, fps, pending)
    finally:
        stop.set()
        stream.close()
        if fh is not None:
            fh.close()
        state["cancelled"] = _stop
        state["finished"] = True
        state["wall_s"] = round(time.perf_counter() - started, 1)
        save_progress()
    print(f"[video-eval] done: {state['frames_processed']} frames, "
          f"{state['errors_count']} errors, cancelled={state['cancelled']}, "
          f"{state['wall_s']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
