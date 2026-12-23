"""Run a model over a video test set and keep every prediction it made.

The video-shaped counterpart of an eval's match table: the model is asked once,
and every report after — false alarms per hour under an alert rule, per-frame
metrics against dense labels, confidence sweeps — is computed offline from what
is written here. So nothing is rendered and nothing is thresholded at the
operating point; every box down to the run's ``prediction_floor`` is kept.

One JSON-lines file per clip, ``<run_dir>/<video pk>.jsonl``:

* line 1, the header — ``{"kind": "header", "version", "video_id",
  "video_name", "fps", "width", "height", "frame_count", "stride", "floor",
  "box_fields"}``;
* then one line per *scored* frame, in frame order —
  ``{"f": <frame index>, "t": <seconds>, "b": [[class, conf, cx, cy, w, h], …],
  "brightness": …, "contrast": …}``, boxes normalized center-xywh like every
  ``/predict_image`` answer; or ``{"f", "t", "error": "…"}`` for a frame the
  model failed on, kept so a gap in the timeline is explained rather than
  silently read as "nothing detected".

Frames between strides are *not* written: a report must know which instants
the model actually looked at, and a held box is not an observation. ``t`` is
``f / fps`` — exact for constant-frame-rate video, which is what test clips
should be (see docs/video-evals.md).
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import shutil
import threading
import time
from pathlib import Path

from django.conf import settings
from django.utils import timezone

from fleet.services.paths import videos_root
from videos.services import frame_stream

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
BOX_FIELDS = ["class", "conf", "cx", "cy", "w", "h"]

#: The standard detection rate for new video evals and for production (agreed
#: 2026-12-03): 10 detections a second, i.e. the model on every 3rd frame of a
#: 30 fps clip (DeepStream nvinfer ``interval=2``). Runs queued before it keep
#: the stride they ran at and are not re-run; only new runs follow it.
STANDARD_DETS_PER_SECOND = 10
STANDARD_FRAME_STRIDE = 3

#: A run of failures this long means the model cannot run at all, not that a
#: frame was odd — same rule as the dataset inference runs.
MAX_CONSECUTIVE_ERRORS = 5

#: Progress and the cancel flag are written/read every this many frames rather
#: than every frame: a 10-minute clip at stride 1 is 18,000 frames, and two
#: queries per frame would be most of the database's traffic for the run.
PROGRESS_EVERY = 10


def evals_dir() -> Path:
    """``<videos_root>/evals`` — under the videos root because the trainer must
    read the scratch frame each call writes, and that root is already shared
    with it (the inference action's scratch frame lives there too). A directory,
    so the video importer's file listing never offers its contents."""
    d = videos_root() / "evals"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_dir(run) -> Path:
    return evals_dir() / str(run.pk)


def predictions_path(run, video_id: int) -> Path:
    return run_dir(run) / f"{video_id}.jsonl"


def remove_outputs(run) -> None:
    shutil.rmtree(run_dir(run), ignore_errors=True)


def build_payload(run) -> dict:
    """The ``/predict_image`` payload for ``run``, asking for every box down to
    its floor rather than its operating threshold."""
    from videos.services.inference import build_predict_payload

    return {**build_predict_payload(run), "score_threshold": run.prediction_floor}


def _compact_box(box: dict) -> list:
    return [
        box.get("class_name", "?"),
        round(float(box.get("confidence", 0.0)), 4),
        round(float(box["cx"]), 5), round(float(box["cy"]), 5),
        round(float(box["w"]), 5), round(float(box["h"]), 5),
    ]


#: A VLM names classes, it does not locate them: each one is stored as a box
#: over the whole frame, so the alert rule (time-based) reads it like any
#: detection. A free-text run claims at confidence 1.0 (a flat sweep); a scored
#: run (``vlm_scored``) puts the class's P(yes) there instead.
_FULL_FRAME = (1.0, 0.5, 0.5, 1.0, 1.0)


def _vlm_matchers(run):
    from vlm.services import grading

    return grading.compile_matchers(run.vlm_classes or [])


def _ask_vlm_scored(run, path: Path) -> dict:
    """One frame of a confidence-scored VLM run: one yes/no question per class
    (``vlm_prompt`` is the ``{class}`` template), each scored by P(yes).

    ``b`` holds a full-frame box per class at its P(yes), down to the run's
    prediction floor; ``s`` keeps every class's unrounded score, so frame
    metrics can rank frames the boxes leave out."""
    from vlm.services import dataset_runner

    started = time.perf_counter()
    answer = dataset_runner._ask_scored(
        run, run.node if run.node_id else None, path, None,
        run.vlm_config_snapshot or {}, run.vlm_prompt, run.vlm_classes or [])
    scores = answer["scores"]
    return {
        "b": [[name, round(p, 6), *_FULL_FRAME[1:]] for name, p in scores.items()
              if p is not None and p >= run.prediction_floor],
        "s": scores,
        "text": answer["text"],
        "ms": answer.get("latency_ms") or int((time.perf_counter() - started) * 1000),
    }


def _ask_vlm(run, path: Path, matchers) -> dict:
    """One frame's VLM answer as a prediction record: ``b`` (a full-frame box
    per class named), the raw ``text`` and the call's ``ms``."""
    from vlm.services import backend, grading

    if run.vlm_scored:
        return _ask_vlm_scored(run, path)
    started = time.perf_counter()
    if run.node_id:
        # The frame is sent with the call; the VLM loop stays here, so progress,
        # Stop and the prediction files work exactly as for a local run.
        answer = backend.infer_on_node(run.node, str(path), run.vlm_config_snapshot or {},
                                       run.vlm_prompt)
    else:
        answer = backend.infer(str(path), run.vlm_config_snapshot or {}, run.vlm_prompt)
    text = (answer.get("text") or "").strip()
    named = grading.predict_classes(text, matchers, negation=run.vlm_negation_aware)
    return {
        "b": [[name, *_FULL_FRAME] for name in named],
        "text": text,
        "ms": answer.get("latency_ms") or int((time.perf_counter() - started) * 1000),
    }


def read_predictions(path: Path) -> tuple[dict, list[dict]]:
    """``(header, frame records)`` from one clip's prediction file."""
    with path.open() as fh:
        header = json.loads(fh.readline())
        frames = [json.loads(line) for line in fh if line.strip()]
    return header, frames


def summarize_video(header: dict, frames: list[dict], score_threshold: float,
                    *, negative: bool) -> dict:
    """The per-clip numbers ``VideoEvalRun.results`` keeps, at the operating
    threshold — enough for the changelist and the run page; anything rule- or
    sweep-shaped is the report's to compute from the file."""
    scored = [f for f in frames if "error" not in f]
    per_class: dict[str, dict] = {}
    frames_with_detection = 0
    boxes_at_operating = 0
    for frame in scored:
        hits = [b for b in frame["b"] if b[1] >= score_threshold]
        if hits:
            frames_with_detection += 1
        boxes_at_operating += len(hits)
        seen = set()
        for cls, *_ in hits:
            entry = per_class.setdefault(cls, {"frames": 0, "boxes": 0})
            entry["boxes"] += 1
            if cls not in seen:
                entry["frames"] += 1
                seen.add(cls)

    brightness = [f["brightness"] for f in scored if f.get("brightness") is not None]
    fps = header.get("fps") or 0.0
    last = frames[-1]["f"] if frames else 0
    return {
        "name": header.get("video_name", ""),
        "negative": negative,
        "fps": fps,
        "width": header.get("width"),
        "height": header.get("height"),
        "duration_s": round((last + 1) / fps, 3) if fps else None,
        "frames_scored": len(scored),
        "errors": len(frames) - len(scored),
        "frames_with_detection": frames_with_detection,
        "detection_frame_rate": (
            round(frames_with_detection / len(scored), 4) if scored else None),
        "boxes_at_operating": boxes_at_operating,
        "per_class": dict(sorted(per_class.items())),
        "mean_brightness": (
            round(sum(brightness) / len(brightness), 2) if brightness else None),
    }


#: The confidence histogram's range: per-frame max confidence binned in
#: ``CONF_HIST_STEP`` steps from ``CONF_HIST_LO`` to 1.0. Anything under the
#: low end is not counted, so a slider over it cannot go lower — a cut that
#: keeps one pass over a big run's files cheap enough to cache per clip.
CONF_HIST_LO = 0.3
CONF_HIST_STEP = 0.01
_CONF_HIST_BINS = round((1.0 - CONF_HIST_LO) / CONF_HIST_STEP) + 1


def _confidence_histogram_uncached(path: Path) -> dict:
    lo = round(CONF_HIST_LO / CONF_HIST_STEP)
    bins = [0] * _CONF_HIST_BINS
    scored = 0
    with path.open() as fh:
        fh.readline()  # header
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if "error" in rec:
                continue
            scored += 1
            top = max((b[1] for b in rec.get("b") or []), default=None)
            if top is None:
                continue
            i = int(top / CONF_HIST_STEP + 1e-6) - lo
            if i >= 0:
                bins[min(i, _CONF_HIST_BINS - 1)] += 1
    return {"scored": scored, "bins": bins}


def confidence_histogram(run, video_id: int) -> dict | None:
    """``{"scored", "bins"}`` for one clip: how many scored frames had their
    highest box confidence in each ``CONF_HIST_STEP`` bin from
    ``CONF_HIST_LO`` up, so "frames that fired at ≥ t" is the sum of the bins
    from ``t``. Cached beside the predictions, keyed on the file's size and
    mtime, so a run still writing a clip is recounted when it grows. ``None``
    for a clip with no prediction file."""
    path = predictions_path(run, video_id)
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    # Whole seconds on both sides: see video_arrays.whole_second_ns.
    key = [st.st_size, st.st_mtime_ns // 10**9 * 10**9, CONF_HIST_LO, CONF_HIST_STEP]
    cache = run_dir(run) / "conf_hist" / f"{video_id}.json"
    try:
        cached = json.loads(cache.read_text())
        old = cached.get("key")
        if isinstance(old, list) and len(old) == 4 and isinstance(old[1], int):
            old = [old[0], old[1] // 10**9 * 10**9, *old[2:]]
        if old == key:
            return cached["hist"]
    except (OSError, ValueError):
        pass
    hist = _confidence_histogram_uncached(path)
    try:
        cache.parent.mkdir(exist_ok=True)
        tmp = cache.with_name(f"{cache.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"key": key, "hist": hist}))
        tmp.replace(cache)
    except OSError:
        logger.warning("could not cache the confidence histogram for %s", path, exc_info=True)
    return hist


#: Seconds between progress polls of a node-side video eval.
NODE_POLL_INTERVAL = 5
#: How long a node may stop answering mid-run before the run counts it as lost.
#: A network blip or a slow /status under load is ridden out; a reboot is not.
NODE_UNREACHABLE_GRACE = 15 * 60
#: How long to wait for a lost node to come back before giving up on the run.
NODE_RETURN_WAIT = 60 * 60
NODE_RETURN_POLL = 30
#: Relaunches after a lost node, before the run is marked as failed.
NODE_LOST_RETRIES = 3
#: Relaunches after the job process died on a node that stayed up (a segfault,
#: an OOM kill) without finishing a single new clip in between. An attempt
#: that finished clips resets the count, so only a crash that keeps coming
#: back at the same place gives up.
NODE_CRASH_RETRIES = 3


class NodeLost(RuntimeError):
    """The node dropped the job: it stopped answering for longer than the grace
    period, or it answers but has no record of the run (it restarted)."""


class NodeCrashed(RuntimeError):
    """The job process died by a signal (segfault, OOM kill) on a node that is
    still up. Worth another try from the clips already finished."""


def _local_done(out: Path) -> list:
    """``videos_done`` from the node's ``progress.json`` as pulled here, or []."""
    try:
        return json.loads((out / "progress.json").read_text()).get("videos_done") or []
    except (OSError, ValueError, AttributeError):
        return []


def _harvest(run, done_ids, negatives: set) -> int:
    """Summarize into ``run.results`` every clip in ``done_ids`` (the node closes
    a clip's file before listing it there) whose file is here and reads whole.
    Returns how many were added; the caller saves ``results``."""
    added = 0
    for vid in done_ids or []:
        key = str(vid)
        if key in run.results:
            continue
        path = predictions_path(run, int(vid))
        if not path.exists():
            continue  # not pulled yet
        try:
            header, frames = read_predictions(path)
        except ValueError:
            continue
        run.results[key] = summarize_video(
            header, frames, run.score_threshold, negative=int(vid) in negatives)
        added += 1
    return added


def _frames_in(summaries) -> tuple[int, int]:
    """(frames incl. failed ones, failed frames) over per-clip summaries."""
    summaries = list(summaries)
    errors = sum(int(s.get("errors") or 0) for s in summaries)
    return errors + sum(int(s.get("frames_scored") or 0) for s in summaries), errors


def _poll_status(run, node, state: dict) -> dict | None:
    """One status poll. ``None`` when the node did not answer (inside the grace
    period); :class:`NodeLost` once it has been silent for too long."""
    import requests

    from training.services import runner

    try:
        status = runner.fetch_video_eval_status(run)
    except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
        resp = getattr(exc, "response", None)
        if resp is not None and resp.status_code < 500:
            raise  # a 4xx is a real answer (bad token, bad request), not an outage
        now = time.monotonic()
        state.setdefault("silent_since", now)
        silent = now - state["silent_since"]
        if silent >= NODE_UNREACHABLE_GRACE:
            raise NodeLost(f"build node {node.name} stopped answering for "
                           f"{int(silent // 60)} min ({exc})") from exc
        logger.warning("video eval #%s: node %s not answering (%ds): %s",
                       run.pk, node.name, int(silent), exc)
        return None
    state.pop("silent_since", None)
    if status.get("status") == "unknown":
        raise NodeLost(f"build node {node.name} has no record of this video eval "
                       f"(it restarted?)")
    return status


def _wait_for_node(run, node) -> bool:
    """Block until ``node`` can take jobs again. False if the run was stopped
    meanwhile; raises once :data:`NODE_RETURN_WAIT` runs out."""
    from training.services import compute

    deadline = time.monotonic() + NODE_RETURN_WAIT
    while True:
        run.refresh_from_db(fields=["status"])
        if run.status == run.CANCEL_REQUESTED:
            return False
        try:
            compute.require_compute(node)
            return True
        except compute.ComputeError as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"build node {node.name} did not come back within "
                                   f"{NODE_RETURN_WAIT // 60} min: {exc}") from exc
        time.sleep(NODE_RETURN_POLL)


def _node_attempt(run, node, payload: dict, request: dict, videos: list,
                  request_path: str, out: Path, negatives: set, *,
                  salvage: bool = False) -> bool:
    """Stage, launch and follow one run of the job on ``node``; collect its files.
    Returns whether it was cancelled. Raises :class:`NodeLost` if the node drops
    it, :class:`NodeCrashed` if its process dies by a signal.

    Only the clips of ``videos`` without a summary in ``run.results`` are sent;
    clips the node finishes are summarized as they arrive (``NodeSync`` pulls
    every few minutes), so whatever stops this attempt keeps them.

    ``salvage`` (a retry, or a resumed run): first adopt the job if the node is
    still running it — this RQ job died, the node did not — otherwise bring
    back whatever an earlier attempt left on the node before starting anew.
    """
    import requests

    from training.jobs import _launch
    from training.services import compute, runner

    try:
        running = runner.fetch_video_eval_status(run).get("status") == "running"
    except requests.RequestException:
        running = False
    adopted = salvage and running
    if running and not adopted:
        runner.stop_video_eval(run)  # a stale launch; this one starts fresh
    if adopted:
        logger.info("video eval #%s: adopted the job still running on %s", run.pk, node.name)
    else:
        if salvage:
            try:
                compute.pull(node, str(out))
            except Exception as exc:  # noqa: BLE001 - nothing left there is fine
                logger.warning("video eval #%s: could not pull leftovers from %s: %s",
                               run.pk, node.name, exc)
            if _harvest(run, _local_done(out), negatives):
                run.save(update_fields=["results"])
        remaining = [v for v in videos if str(v.pk) not in run.results]
        if not remaining:
            return False
        (out / "progress.json").unlink(missing_ok=True)
        for video in remaining:  # half-written by an earlier attempt
            predictions_path(run, video.pk).unlink(missing_ok=True)
        compute.release(node, str(out))  # a previous attempt's files, if any
        request = {**request, "videos": [
            {"id": v.pk, "name": v.name, "path": str(v.path())} for v in remaining]}
        compute.stage_payload(node, payload, request_path, request, str(out))
        _launch(run, runner.launch_video_eval, request_path=request_path)

    sync = compute.NodeSync(node, str(out))
    cancelled = False
    poll_state: dict = {}
    done: list = []
    try:
        while True:
            time.sleep(NODE_POLL_INTERVAL)
            status = _poll_status(run, node, poll_state)
            if status is None:
                continue
            progress = status.get("progress") or {}
            done = progress.get("videos_done") or done
            sync.tick()
            fields = ["frames_processed", "errors_count"]
            if _harvest(run, done, negatives):
                fields.append("results")
            # Clips this attempt finished are in its own count; earlier ones are not.
            this_attempt = {str(v) for v in done}
            base, base_errors = _frames_in(
                s for k, s in run.results.items() if k not in this_attempt)
            run.frames_processed = base + int(progress.get("frames_processed") or 0)
            run.errors_count = base_errors + int(progress.get("errors_count") or 0)
            run.save(update_fields=fields)
            state = status.get("status")
            if not cancelled:
                run.refresh_from_db(fields=["status"])
                if run.status == run.CANCEL_REQUESTED:
                    runner.stop_video_eval(run)
                    cancelled = True
                    continue
            if state == "ok" or (cancelled and state == "error"):
                break
            if state == "error":
                returncode = status.get("returncode")
                message = (f"video eval failed on build node {node.name} "
                           f"(exit code {returncode}):\n"
                           f"{(status.get('log_tail') or '')[-3000:]}")
                if isinstance(returncode, int) and returncode < 0:
                    raise NodeCrashed(message)
                raise RuntimeError(message)
    except NodeLost:
        # The node is gone; what the periodic pulls brought back is kept.
        if _harvest(run, done, negatives):
            run.save(update_fields=["results"])
        raise
    except Exception:
        sync.collect_quietly()
        if _harvest(run, _local_done(out), negatives):
            run.save(update_fields=["results"])
        raise
    sync.collect()
    return cancelled


def _run_on_node(run, videos, payload: dict, stride: int, out: Path, *,
                 salvage: bool = False) -> dict:
    """The frame loop on a build node, as one job (``video_eval_job.py`` there).

    Sending each frame to a remote ``/predict_image`` would move the whole clip
    over the network one JPEG at a time; instead the clips and the model go once
    (cached on the node for the next run), the node writes the same per-clip
    files this module writes, and they are summarized here exactly as a local
    run's are.

    A node that drops the job — silent past :data:`NODE_UNREACHABLE_GRACE`, or
    back up with no record of it — is waited for and the job sent again, up to
    :data:`NODE_LOST_RETRIES` times; a job process that crashes on a live node
    is sent again at once (:data:`NODE_CRASH_RETRIES`). Either way only the
    clips not finished yet go, and all of it happens inside this one RQ job so
    a batch chained behind it on the same node keeps waiting its turn.

    ``salvage``: this RQ job resumes an earlier one — adopt the node's job if it
    is still running, or bring back what it left there.
    """
    node = run.node
    negatives = set(run.negative_videos.values_list("pk", flat=True))
    request = {
        "output_dir": str(out),
        "payload": payload,
        "stride": stride,
        "batch_size": max(1, int(getattr(settings, "VIDEO_EVAL_BATCH_SIZE", 16))),
        "floor": run.prediction_floor,
        "format_version": FORMAT_VERSION,
        "box_fields": BOX_FIELDS,
        "max_consecutive_errors": MAX_CONSECUTIVE_ERRORS,
    }
    # Only ever written on the node; nothing here reads it back.
    request_path = str(evals_dir() / ".node-requests" / f"{run.pk}.yaml")
    started = time.perf_counter()
    lost = crashes = 0
    while True:
        finished_before = len(run.results)
        try:
            cancelled = _node_attempt(run, node, payload, request, videos, request_path,
                                      out, negatives, salvage=salvage)
            break
        except NodeLost as exc:
            lost += 1
            if lost > NODE_LOST_RETRIES:
                raise RuntimeError(f"{exc} — gave up after {NODE_LOST_RETRIES} restarts")
            logger.warning("video eval #%s: %s; restart %d/%d once it is back",
                           run.pk, exc, lost, NODE_LOST_RETRIES)
            # Visible on the run's page while it waits; cleared on success below.
            run.last_error = (f"{exc}. Continuing from the {len(run.results)} finished "
                              f"clip(s) once the node is back (restart {lost} of "
                              f"{NODE_LOST_RETRIES}).")
            run.save(update_fields=["last_error"])
            if not _wait_for_node(run, node):
                cancelled = True
                break
        except NodeCrashed as exc:
            crashes = 1 if len(run.results) > finished_before else crashes + 1
            if crashes > NODE_CRASH_RETRIES:
                raise RuntimeError(f"{exc}\n— gave up after {NODE_CRASH_RETRIES} crashes "
                                   f"in a row with no clip finished in between")
            logger.warning("video eval #%s crashed on %s; relaunch %d/%d from %d "
                           "finished clip(s)", run.pk, node.name, crashes,
                           NODE_CRASH_RETRIES, len(run.results))
            run.last_error = (f"The job crashed on {node.name}; relaunched from the "
                              f"{len(run.results)} finished clip(s) (crash {crashes} of "
                              f"{NODE_CRASH_RETRIES}).\n{exc}")
            run.save(update_fields=["last_error"])
        salvage = True
    if lost or crashes:
        run.last_error = ""
        run.save(update_fields=["last_error"])

    for video in videos:
        if str(video.pk) in run.results:
            continue
        path = predictions_path(run, video.pk)
        if not path.exists():
            continue
        try:
            header, frames = read_predictions(path)
        except ValueError:
            # A clip cut off mid-line by a hard stop; its frames are not trustworthy.
            continue
        # A clip a stop cut short (the job closes it valid).
        run.results[str(video.pk)] = summarize_video(
            header, frames, run.score_threshold, negative=video.pk in negatives)
    run.frames_processed, run.errors_count = _frames_in(run.results.values())
    run.save(update_fields=["results", "frames_processed", "errors_count"])
    return {
        "cancelled": cancelled,
        "videos": len(run.results),
        "frames_processed": run.frames_processed,
        "errors": run.errors_count,
        "wall_s": round(time.perf_counter() - started, 1),
        "finished_at": timezone.now(),
        "node": node.name,
    }


def _frame_count(path: Path) -> tuple[int, float]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        return (int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
                float(capture.get(cv2.CAP_PROP_FPS) or 0.0))
    finally:
        capture.release()


def run_video_eval(run, *, resume: bool = False) -> dict:
    """Score every clip of ``run``, writing one prediction file each.

    ``resume`` keeps the clips an earlier attempt finished — those with a
    summary in ``results`` and their prediction file on disk — and scores only
    the rest; a clip that attempt was in the middle of starts over. A node run
    also adopts its job if the node is still running it, and counts the clips
    the node finished whose files reached this machine.

    Returns ``{"cancelled": bool, ...}``; the caller records the terminal
    status. Progress (``frames_processed``) and the per-clip ``results`` are
    written as the run goes, so its page can be watched.
    """
    import cv2

    from fleet.services.measures import measure_gray
    from training.services import runner

    videos = list(run.videos.order_by("pk"))
    negatives = set(run.negative_videos.values_list("pk", flat=True))
    if not videos:
        raise RuntimeError("This run has no videos to score.")
    missing = [v.name for v in videos if not v.exists()]
    if missing:
        raise RuntimeError(f"Video file(s) missing on disk: {', '.join(missing)}")

    vlm = run.model_source == run.VLM
    if vlm:
        payload = None
        if run.node_id:
            # Before any frame: a node without a VLM backend, or the first copy of
            # the weights, is a setup problem to report at once, not per frame.
            from vlm.services import backend as vlm_backend

            vlm_backend.prepare_node(run.node, run.vlm_config_snapshot or {})
    else:
        # Repeated here though the admin pre-flights it at submit: a bundle or
        # artifact can vanish between queueing and running.
        payload = build_payload(run)
    stride = max(1, run.frame_stride)

    out = run_dir(run)
    on_node = bool(run.node_id) and not vlm
    if on_node and resume:
        # Clips the node finished before this run stopped, if their files made it
        # back here but never got a summary (the job died before reading them).
        if _harvest(run, _local_done(out), negatives):
            run.save(update_fields=["results"])
    elif on_node and out.is_dir():
        # A fresh start: nothing an earlier attempt left may pass for this one's.
        (out / "progress.json").unlink(missing_ok=True)
        for stale in out.glob("*.jsonl"):
            stale.unlink()
    kept: dict = {}
    if resume:
        kept = {key: summary for key, summary in (run.results or {}).items()
                if predictions_path(run, int(key)).exists()}

    run.frames_total = sum(
        (count + stride - 1) // stride
        for count, _fps in (_frame_count(v.path()) for v in videos))
    run.errors_count = sum(int(s.get("errors") or 0) for s in kept.values())
    run.frames_processed = run.errors_count + sum(
        int(s.get("frames_scored") or 0) for s in kept.values())
    run.results = kept
    run.save(update_fields=["frames_total", "frames_processed", "errors_count", "results"])
    if kept:
        videos = [v for v in videos if str(v.pk) not in kept]

    out.mkdir(parents=True, exist_ok=True)
    if getattr(run, "backend", None) == run.DEEPSTREAM and not vlm:
        from videos.services import ds_eval

        why_not = ds_eval.ineligible(run)
        if why_not:
            raise RuntimeError(f"This run is set to DeepStream, but {why_not}.")
        return ds_eval.run_eval(run, videos, stride, out, resume=resume)
    if on_node:
        return _run_on_node(run, videos, payload, stride, out, salvage=resume)
    batch_size = 1 if vlm else max(1, int(getattr(settings, "VIDEO_EVAL_BATCH_SIZE", 16)))
    if vlm:
        # The VLM backend only mounts data/, wherever videos_dir points.
        from vlm.services.runner import frames_dir

        scratch_dir = frames_dir() / f"video_eval_{run.pk}"
        matchers = _vlm_matchers(run)

        def predict_batch(paths: list[Path]) -> list[dict]:
            return [_ask_vlm(run, path, matchers) for path in paths]
    else:
        scratch_dir = evals_dir() / f".{run.pk}_frames"

        def predict_batch(paths: list[Path]) -> list[dict]:
            answers = runner.predict_images(payload, [str(p) for p in paths])
            return [{"b": [_compact_box(b) for b in boxes or []]} for boxes in answers]
    shutil.rmtree(scratch_dir, ignore_errors=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    sequence = itertools.count()

    def prepare(frame) -> tuple[Path, dict | None]:
        # Still a JPEG file — the trainer (or VLM backend) reads it by path — and
        # cv2.imwrite as ever, so the pixels are the ones every earlier run and
        # the build node's in-memory JPEG see. Written on a pool thread.
        path = scratch_dir / f"{next(sequence)}.jpg"
        if not cv2.imwrite(str(path), frame):
            raise RuntimeError("could not write the frame JPEG")
        return path, measure_gray(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

    def cancel_requested() -> bool:
        run.refresh_from_db(fields=["status"])
        return run.status == run.CANCEL_REQUESTED

    def save_progress() -> None:
        run.save(update_fields=["frames_processed", "errors_count"])

    cancelled = False
    consecutive_errors = 0
    last_checked = 0

    def flush(fh, fps: float, pending: list, frames: list) -> None:
        """Score ``pending`` [(index, future)] in one call and write its records.

        A failed batch is retried a frame at a time, so one bad frame costs
        itself only; the consecutive-error rule counts frames, as before."""
        nonlocal consecutive_errors
        if not pending:
            return
        prepared: list = []
        for _index, future in pending:
            try:
                prepared.append(future.result())
            except Exception as exc:  # noqa: BLE001
                prepared.append(exc)
        good = [i for i, p in enumerate(prepared) if not isinstance(p, Exception)]
        answers: dict = {}
        try:
            for i, answer in zip(good, predict_batch([prepared[i][0] for i in good])):
                answers[i] = answer
        except Exception:  # noqa: BLE001 - fall back to one frame at a time
            for i in good:
                try:
                    answers[i] = predict_batch([prepared[i][0]])[0]
                except Exception as exc:  # noqa: BLE001
                    answers[i] = exc
        try:
            for i, (index, _future) in enumerate(pending):
                record = {"f": index, "t": round(index / fps, 4)}
                answer = prepared[i] if isinstance(prepared[i], Exception) else answers[i]
                if isinstance(answer, Exception):
                    consecutive_errors += 1
                    run.errors_count += 1
                    record["error"] = str(answer)
                    if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                        raise RuntimeError(
                            f"{consecutive_errors} frames in a row failed — "
                            f"giving up. Last error: {answer}") from answer
                else:
                    consecutive_errors = 0
                    record.update(answer)
                    measured = prepared[i][1]
                    if measured:
                        record["brightness"] = measured["brightness"]
                        record["contrast"] = measured["contrast"]
                fh.write(json.dumps(record, separators=(",", ":")) + "\n")
                frames.append(record)
                run.frames_processed += 1
        finally:
            for p in prepared:
                if not isinstance(p, Exception):
                    p[0].unlink(missing_ok=True)

    def finish_clip(video, header, frames) -> None:
        # A clip cut short by Stop still gets its summary: its frames are
        # already paid for.
        run.results[str(video.pk)] = summarize_video(
            header, frames, run.score_threshold, negative=video.pk in negatives)
        run.save(update_fields=["results", "frames_processed", "errors_count"])

    stop = threading.Event()
    # Resolved here: Video.path() reads a settings row, and the reader thread
    # must not touch the database.
    paths = {v.pk: str(v.path()) for v in videos}
    stream = frame_stream.frame_stream(
        videos, stride, prepare, stop,
        workers=frame_stream.default_workers(), depth=max(8, batch_size * 4),
        video_path=lambda v: paths[v.pk])
    started = time.perf_counter()
    fh = None
    clip = None  # (video, header, frames) of the open clip
    fps = 25.0
    pending: list = []
    try:
        for event in stream:
            kind, video = event[0], event[1]
            if kind == "open":
                meta = event[2]
                fps = meta["fps"]
                header = {
                    "kind": "header",
                    "version": FORMAT_VERSION,
                    "video_id": video.pk,
                    "video_name": video.name,
                    **meta,
                    "stride": stride,
                    "floor": run.prediction_floor,
                    "box_fields": BOX_FIELDS,
                }
                if vlm:
                    header["vlm"] = {"prompt": run.vlm_prompt, "classes": run.vlm_classes,
                                     "negation_aware": run.vlm_negation_aware,
                                     "scored": run.vlm_scored}
                clip = (video, header, [])
                fh = predictions_path(run, video.pk).open("w")
                fh.write(json.dumps(header) + "\n")
                continue
            if kind == "frame":
                pending.append((event[2], event[3]))
                if len(pending) < batch_size:
                    continue
            flush(fh, fps, pending, clip[2])
            pending = []
            if kind == "close":
                fh.close()
                fh = None
                finish_clip(*clip)
                clip = None
            if run.frames_processed - last_checked >= PROGRESS_EVERY:
                last_checked = run.frames_processed
                save_progress()
                if cancel_requested():
                    cancelled = True
                    break
        if cancelled and fh is not None:
            # Stopped mid-clip: score what is already decoded, close it valid.
            flush(fh, fps, pending, clip[2])
            fh.close()
            fh = None
            finish_clip(*clip)
    finally:
        stop.set()
        stream.close()
        if fh is not None:
            fh.close()
        shutil.rmtree(scratch_dir, ignore_errors=True)
        save_progress()
        if vlm and run.node_id:
            from vlm.services import backend as vlm_backend

            vlm_backend.unload_node(run.node)

    return {
        "cancelled": cancelled,
        "videos": len(run.results),
        "frames_processed": run.frames_processed,
        "errors": run.errors_count,
        "wall_s": round(time.perf_counter() - started, 1),
        "finished_at": timezone.now(),
    }
