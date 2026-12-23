"""Walk video clips on a reader thread, preparing frames on a thread pool.

The local video eval's half of the throughput work the build node does in
``friendy_chachkalica/video_eval_job.py`` — keep the two
``frame_stream`` functions in step. Decoding, per-frame CPU work (the JPEG the trainer reads, the
brightness/contrast measure) and the model call all overlap instead of taking
turns on one core.
"""

from __future__ import annotations

import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor


def default_workers() -> int:
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        cpus = os.cpu_count() or 2
    return max(2, min(8, cpus - 1))


def frame_stream(videos, stride: int, prepare, stop: threading.Event, *,
                 workers: int, depth: int, video_path):
    """Walk every clip on a reader thread; yield its events in order.

    Yields ``("open", video, meta)``, then ``("frame", video, index, future)``
    per scored frame — ``future`` resolves to ``prepare(frame)``, run on a pool
    of ``workers`` threads — then ``("close", video)``. Decoding the stream,
    preparing frames and the caller's GPU work all overlap; at most ``depth``
    events wait unconsumed. Set ``stop`` to end the walk early (the generator
    must then be closed or drained). A reader failure is re-raised here.

    ``video_path(video)`` names each clip's file. It runs on the reader thread,
    so it must not touch the database — resolve paths before calling this.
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
                capture = cv2.VideoCapture(str(video_path(video)))
                if not capture.isOpened():
                    raise RuntimeError(f"Could not open video: {video_path(video)}")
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
