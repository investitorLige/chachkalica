"""Video evals run through DeepStream (the ``ds-eval`` service, ``deepstream/``).

The run's model goes to the service as the trainer's TensorRT-ready ONNX
(``/export_trt_onnx``: a CPU export, independent of any TensorRT version); the
service compiles it into the Triton model repository on the TensorRT that
DeepStream 9.1 ships (10.16) and runs every clip through NVDEC → nvinferserver →
NvSORT, writing the same per-clip files :mod:`videos.services.video_eval`
documents, each box with the tracker id it was associated with (``"tid"``).

So a DeepStream run is scored by everything that scores a trainer run, and the
tracker ids are what the alerts page's per-track rule counts.

A trained model runs here on the ``raw`` pipeline and on the two person
pipelines that need no tiling: ``people_detect_first`` and ``people_gate_full``.
For those the person detector runs as a first nvinferserver stage and the model
as a second one on the person regions it leaves (``deepstream/dsrunner/regions.py``
crops them exactly as chachak does). The detector's ONNX is copied into the
engine store's sources and built on DeepStream's TensorRT like the model's.
Tiled pipelines need more DeepStream stages, and a VLM is not a detector.

**On a build node** (``run.node`` set): a full node installed with its
DeepStream runner (``deepstream/Dockerfile.node``, a second container beside the
node) answers the same API under ``/ds/*``. The clips and the ONNX are staged to
the node at the same paths (``training.services.compute``), the engine is built
there for that GPU (it stays in the node's own engine store, not in this box's
Engines list), and the prediction files come back by the node sync as clips
finish. A resumed run adopts the node's eval if it is still running, else
brings back what it left there and sends only the clips not finished yet.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from pathlib import Path

from django.conf import settings
from django.utils import timezone

logger = logging.getLogger(__name__)

POLL_S = 5
#: How long to wait for another eval to free the GPU before giving up.
BUSY_WAIT_S = 6 * 3600
REQUEST_TIMEOUT = 30
#: How often a long call to a build node checks that the node has not rebooted.
BOOT_WATCH_S = 30


def base_url() -> str:
    return (os.environ.get("DS_EVAL_URL") or getattr(settings, "DS_EVAL_URL", "")
            or "http://ds-eval:8210").rstrip("/")


def triton_root() -> Path:
    """The engine store under the export root (``training.services.engines``)."""
    from training.services import engines

    return engines.root()


#: Pipelines run as person detector -> regions -> model (``dsrunner/regions.py``).
REGION_PIPELINES = ("people_detect_first", "people_gate_full")
#: The person detector's floor: chachak's ``DetectorConfig.score_threshold``
#: default, which is what the trainer path runs with (it sends none).
DETECTOR_SCORE_THRESHOLD = 0.5
#: chachak's ``merge_nms_iou`` default, for a run that leaves it blank.
MERGE_NMS_IOU = 0.5


def ineligible(run) -> str | None:
    """Why ``run`` cannot run on DeepStream, or None when it can. (Whether a
    build node has a DeepStream runner is asked of the node when the run starts.)"""
    if run.model_source != run.TRAINED or run.trained_model_id is None:
        return "only a trained model (not an export, bundle or VLM) runs on DeepStream so far"
    if run.pipeline != run.RAW and run.pipeline not in REGION_PIPELINES:
        return (f"the {run.pipeline!r} pipeline needs more DeepStream stages; raw, "
                f"{' and '.join(REGION_PIPELINES)} run there so far")
    if run.pipeline in REGION_PIPELINES and not (run.detector_checkpoint or "").strip():
        return f"the {run.pipeline!r} pipeline needs a person detector checkpoint"
    return None


def detector_checkpoint(run) -> Path:
    """The run's person detector as a path on this box."""
    from videos.services.inference import _resolve_checkpoint

    return Path(_resolve_checkpoint(run.detector_checkpoint.strip()))


def _detector_source(ckpt: Path) -> Path | None:
    """The standard ONNX (with its ``.meta.json``) of a detector checkpoint: the
    file itself, or ``<stem>.onnx`` beside an engine. Not ``<stem>.trt.onnx``,
    the trainer's TensorRT-prepared graph: it is already cast to fp16, and the
    DeepStream build casts the standard graph itself, per arch."""
    for candidate in ([ckpt] if ckpt.suffix == ".onnx" else [ckpt.with_suffix(".onnx")]):
        if candidate.is_file() and candidate.with_suffix(".meta.json").is_file():
            return candidate
    return None


def detector_name(ckpt: Path, source: Path) -> str:
    """The detector engine's name: its arch and the exact source file, so a
    replaced detector builds a new engine."""
    import json

    st = source.stat()
    digest = hashlib.sha1(f"{source}:{st.st_mtime_ns}:{st.st_size}".encode()).hexdigest()[:10]
    try:
        arch = json.loads(source.with_suffix(".meta.json").read_text()).get("arch") or "det"
    except (OSError, ValueError):
        arch = "det"
    arch = "".join(c if c.isalnum() else "_" for c in arch)
    return f"det_{arch}_{digest}"


def ensure_detector_onnx(run) -> tuple[str, Path]:
    """``(engine name, ONNX)`` for the run's person detector, the ONNX copied into
    the engine store's ``sources/<name>/`` (a path every runner can read, staged
    to a node like the model's). A ``.pt``/``.pth`` detector with no ONNX beside
    it is exported by the trainer, as a model is."""
    import shutil

    import requests

    from training.services import engines, runner

    ckpt = detector_checkpoint(run)
    if not ckpt.exists():
        raise RuntimeError(f"Person detector not found: {ckpt}")
    source = _detector_source(ckpt)
    if source is None:
        if ckpt.suffix not in (".pt", ".pth", ".ckpt"):
            raise RuntimeError(
                f"The person detector {ckpt.name} has no ONNX beside it ({ckpt.stem}.onnx "
                f"with its .meta.json); DeepStream builds its engine from that.")
        st = ckpt.stat()
        digest = hashlib.sha1(f"{ckpt}:{st.st_mtime_ns}:{st.st_size}".encode()).hexdigest()[:10]
        name = f"det_{digest}"
        onnx = engines.sources_root() / name / "model.onnx"
        if not (onnx.is_file() and onnx.with_suffix(".meta.json").is_file()):
            resp = requests.post(f"{runner.base_url()}/export_trt_onnx",
                                 json={"checkpoint_path": str(ckpt), "onnx_path": str(onnx)},
                                 timeout=1800)
            if resp.status_code != 200:
                raise RuntimeError(f"Person detector ONNX export failed (HTTP "
                                   f"{resp.status_code}): {resp.text[:1000]}")
        return name, onnx
    name = detector_name(ckpt, source)
    onnx = engines.sources_root() / name / "model.onnx"
    if not (onnx.is_file() and onnx.with_suffix(".meta.json").is_file()):
        onnx.parent.mkdir(parents=True, exist_ok=True)
        for src, dst in ((source.with_suffix(".meta.json"), onnx.with_suffix(".meta.json")),
                         (source, onnx)):  # the ONNX last: its presence means complete
            tmp = dst.with_name(f".{dst.name}.tmp")
            shutil.copy2(src, tmp)
            tmp.replace(dst)
    return name, onnx


def region_request(run) -> dict:
    """The request's ``regions`` knobs: the run's own, chachak's defaults where blank."""
    return {
        "expand_ratio": float(run.detector_expand_ratio or 0.0),
        "min_box_size": float(run.detector_min_box_size or 0.0),
        "min_person_box_area": float(run.detector_min_person_box_area or 0.0),
        "merge_nms_iou": float(run.merge_nms_iou if run.merge_nms_iou is not None
                               else MERGE_NMS_IOU),
    }


class _Target:
    """Where the DeepStream API is: this box's ds-eval service, or a build node's
    runner behind its ``/ds/*`` proxy (with the node's token)."""

    def __init__(self, node=None):
        self.node = node
        if node is None:
            self.url, self.headers = base_url(), {}
        else:
            from training.services.buildnode import _headers

            self.url, self.headers = f"{node.api_url}/ds", _headers(node)

    @property
    def where(self) -> str:
        return "ds-eval" if self.node is None else f"the DeepStream runner on {self.node.name}"

    def post(self, path: str, body: dict | None = None, *, timeout: float = REQUEST_TIMEOUT):
        import requests

        return requests.post(f"{self.url}{path}", json=body or {}, headers=self.headers,
                             timeout=timeout)

    def get(self, path: str):
        import requests

        return requests.get(f"{self.url}{path}", headers=self.headers, timeout=REQUEST_TIMEOUT)

    def status(self, job_id: str) -> dict:
        resp = self.get(f"/video_evals/{job_id}")
        if resp.status_code == 404 and self.node is not None:
            # Only the node's proxy says 404 here (the runner answers "unknown").
            raise RuntimeError(f"{self.node.name}: {resp.text[:300]}")
        resp.raise_for_status()
        return resp.json()


def model_name(run) -> str:
    """The Triton model's name: the catalogue entry and the exact checkpoint
    file, so retraining into the same path builds a new engine."""
    return model_name_for(run.trained_model)


def model_name_for(tm) -> str:
    """:func:`model_name` for a trained model (also used by the Triton bundle
    export, so a bundle ships the very engine the evals ran)."""
    path = Path(tm.checkpoint_path)
    st = path.stat()
    digest = hashlib.sha1(f"{path}:{st.st_mtime_ns}:{st.st_size}".encode()).hexdigest()[:10]
    arch = "".join(c if c.isalnum() else "_" for c in (tm.arch or "model"))
    return f"tm{tm.pk}_{arch}_{digest}"


def ensure_onnx(run, name: str) -> Path:
    """The model's TensorRT-ready ONNX in the engine store's ``sources/<name>/``,
    exported by the trainer the first time."""
    return ensure_onnx_for(run.trained_model, name)


def ensure_onnx_for(tm, name: str) -> Path:
    """:func:`ensure_onnx` for a trained model."""
    import requests

    from training.services import engines, runner

    onnx = engines.sources_root() / name / "model.onnx"
    if onnx.is_file() and onnx.with_suffix(".meta.json").is_file():
        return onnx
    resp = requests.post(f"{runner.base_url()}/export_trt_onnx",
                         json={"checkpoint_path": tm.checkpoint_path,
                               "onnx_path": str(onnx)}, timeout=1800)
    if resp.status_code != 200:
        raise RuntimeError(f"ONNX export for DeepStream failed (HTTP {resp.status_code}): "
                           f"{resp.text[:1000]}")
    return Path(resp.json()["onnx_path"])


BUILD_TIMEOUT = 3600


def ensure_engine(run, name: str, onnx: Path, *, detector: bool = False):
    """The engine for ``name``, built by the service unless the store already
    has it from this ONNX; recorded (and counted as used) in the Engines list —
    under the run's trained model, or under none for its person ``detector``."""
    import requests

    from training.services import engines

    resp = requests.post(f"{base_url()}/models/build",
                         json={"onnx_path": str(onnx), "name": name,
                               "repo": str(engines.repo_root()),
                               "expect": source_identity(onnx)},
                         timeout=BUILD_TIMEOUT)
    if resp.status_code != 200:
        raise RuntimeError(f"DeepStream engine build failed (HTTP {resp.status_code}): "
                           f"{resp.text[:1000]}")
    return engines.record(resp.json(), trained_model=None if detector else run.trained_model,
                          used=True)


def _probe(path: Path) -> dict:
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        return {"fps": float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0,
                "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
                "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)}
    finally:
        capture.release()


def _post(path: str, body: dict | None = None):
    import requests

    return requests.post(f"{base_url()}{path}", json=body or {}, timeout=REQUEST_TIMEOUT)


def status(job_id: str) -> dict:
    import requests

    resp = requests.get(f"{base_url()}/video_evals/{job_id}", timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def health() -> dict:
    import requests

    resp = requests.get(f"{base_url()}/health", timeout=5)
    resp.raise_for_status()
    return resp.json()


def _node_ready(node) -> None:
    """Refuse up front a node that cannot run DeepStream evals."""
    from training.services import buildnode, compute

    compute.require_compute(node)
    ds = ((buildnode.health(node).get("compute") or {}).get("deepstream") or {})
    if not ds.get("installed"):
        raise RuntimeError(
            f"{node.name} has no DeepStream runner: reinstall it from a blob made by "
            f"buildnode/make_blob.sh (which now carries one), or run this eval here")
    if not ds.get("reachable"):
        raise RuntimeError(f"the DeepStream runner on {node.name} is not answering "
                           f"({ds.get('error') or 'no detail'}); see `docker logs "
                           f"chachkalica-node-ds` there")


def source_identity(onnx: Path) -> dict:
    """Size and SHA-256 of the ONNX as this box has it. The runner refuses to
    build from a copy that differs: on 2026-12-09 a node lost power right after
    receiving a 251 MB ONNX, came back with the first 52 MiB of it (right mtime),
    and the build of that started on it."""
    if not onnx.is_file():
        return {}
    digest = hashlib.sha256()
    with open(onnx, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            digest.update(chunk)
    return {"size": onnx.stat().st_size, "sha256": digest.hexdigest()}


def _node_boot(node) -> str:
    from training.services import buildnode

    return buildnode.health(node).get("boot_id") or ""


def _while_node_up(node, what: str, fn, *args, **kwargs):
    """``fn(*args, **kwargs)``, a long blocking call to ``node`` (staging, an
    engine build), checking every :data:`BOOT_WATCH_S` that the node has not
    rebooted under it. A reboot drops the connection without a word, so the call
    alone would wait out its whole timeout (an hour for a build); this fails
    within a minute of the node being back, or once it has been gone for
    ``NODE_UNREACHABLE_GRACE``. The abandoned call ends with its own timeout."""
    from videos.services.video_eval import NODE_UNREACHABLE_GRACE

    boot = _node_boot(node)
    box: dict = {}

    def call():
        try:
            box["value"] = fn(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
            box["error"] = exc

    worker = threading.Thread(target=call, name=f"node-call-{node.name}", daemon=True)
    worker.start()
    silent_since = None
    while True:
        worker.join(BOOT_WATCH_S)
        if not worker.is_alive():
            break
        try:
            now = _node_boot(node)
            silent_since = None
        except Exception as exc:  # noqa: BLE001 - down for now; the grace decides
            silent_since = silent_since or time.monotonic()
            if time.monotonic() - silent_since > NODE_UNREACHABLE_GRACE:
                raise RuntimeError(
                    f"{node.name} stopped answering for {NODE_UNREACHABLE_GRACE // 60} min "
                    f"during {what}; resume the run once it is back") from exc
            continue
        if boot and now and now != boot:
            raise RuntimeError(
                f"{node.name} rebooted during {what}; files it was writing may have "
                f"been cut short. Resume the run: staging sends again whatever differs "
                f"from this box's copy")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _stage_on_node(node, onnx, videos: list, out: Path) -> None:
    """Mirror the ONNX (with its meta; a list for a model and its detector) and
    the clips onto the node at the same paths. Clips stay cached there, so a
    test set already sent costs a manifest."""
    from training.services import compute

    plan = compute.Plan()
    for path in (onnx if isinstance(onnx, (list, tuple)) else [onnx]):
        compute._add_file(plan, str(path))
    for video in videos:
        plan.roots.add(str(video.path()))
    compute.stage(node, plan)


def run_eval(run, videos: list, stride: int, out: Path, *, resume: bool = False) -> dict:
    """Score ``videos`` of ``run`` on DeepStream (here, or on ``run.node``),
    following the runner until it finishes; clips are summarized into
    ``run.results`` as they close, so a stop or a failure keeps every finished one."""
    from training.services import compute, engines
    from videos.services.video_eval import (NODE_UNREACHABLE_GRACE, _frames_in, _harvest,
                                            _local_done, predictions_path, read_predictions,
                                            summarize_video)

    node = run.node if run.node_id else None
    target = _Target(node)
    negatives = set(run.negative_videos.values_list("pk", flat=True))
    job_id = f"run{run.pk}"
    started = time.perf_counter()

    def cancel_requested() -> bool:
        run.refresh_from_db(fields=["status"])
        return run.status == run.CANCEL_REQUESTED

    adopted = False
    if node is not None:
        _node_ready(node)
    if resume:
        # The RQ job died (a worker restart), the runner did not: follow its eval
        # rather than start the clips over.
        try:
            adopted = target.status(job_id).get("status") == "running"
        except Exception:  # noqa: BLE001 - nothing to adopt
            adopted = False
        if adopted:
            logger.info("video eval #%s: adopted the DeepStream eval still running in %s",
                        run.pk, target.where)
        else:
            if node is not None:
                # What an earlier attempt finished there but never brought back.
                try:
                    compute.pull(node, str(out))
                except Exception as exc:  # noqa: BLE001 - nothing left there is fine
                    logger.warning("video eval #%s: could not pull leftovers from %s: %s",
                                   run.pk, node.name, exc)
            # Clips the runner closed after the last summary was saved.
            if _harvest(run, _local_done(out), negatives):
                run.save(update_fields=["results"])
            videos = [v for v in videos if str(v.pk) not in run.results]

    if not adopted:
        if not videos:
            return _result(run, False, started)
        name = model_name(run)
        onnx = ensure_onnx(run, name)
        detector = ensure_detector_onnx(run) if run.pipeline in REGION_PIPELINES else None
        builds = [(name, onnx, False), *([(*detector, True)] if detector else [])]
        if node is None:
            engine = ensure_engine(run, name, onnx)
            repo = str(Path(engine.path).parent)
            if detector:
                ensure_engine(run, *detector, detector=True)
        else:
            _while_node_up(node, "staging", _stage_on_node, node,
                           [path for _n, path, _d in builds], videos, out)
            compute.release(node, str(out))  # a previous attempt's files, if any
            repo = str(engines.repo_root())
            for build_name, build_onnx, is_detector in builds:
                what = "the person detector's engine build" if is_detector else "the engine build"
                resp = _while_node_up(
                    node, what, target.post, "/models/build",
                    {"onnx_path": str(build_onnx), "name": build_name, "repo": repo,
                     "expect": source_identity(build_onnx)},
                    timeout=BUILD_TIMEOUT + 120)
                if resp.status_code != 200:
                    raise RuntimeError(f"DeepStream {what[4:]} on {node.name} failed "
                                       f"(HTTP {resp.status_code}): {resp.text[:1000]}")
        for video in videos:  # half-written by an earlier attempt
            predictions_path(run, video.pk).unlink(missing_ok=True)
        (out / "progress.json").unlink(missing_ok=True)
        request = {
            "id": job_id,
            "output_dir": str(out),
            "videos": [{"id": v.pk, "name": v.name, "path": str(v.path()), **_probe(v.path())}
                       for v in videos],
            "model": {"name": name, "onnx_path": str(onnx), "repo": repo},
            "stride": stride,
            "floor": run.prediction_floor,
            "pipeline": run.pipeline if detector else run.RAW,
        }
        if detector:
            request["detector"] = {"name": detector[0], "onnx_path": str(detector[1]),
                                   "repo": repo, "score_threshold": DETECTOR_SCORE_THRESHOLD,
                                   "person_class": "person"}
            request["regions"] = region_request(run)

        waited = time.monotonic()
        while True:
            resp = target.post("/video_evals", request)
            if resp.status_code == 202:
                break
            if resp.status_code != 409:
                raise RuntimeError(f"{target.where} refused the run (HTTP {resp.status_code}): "
                                   f"{resp.text[:1000]}")
            if cancel_requested():
                return _result(run, True, started)
            if time.monotonic() - waited > BUSY_WAIT_S:
                raise RuntimeError(f"{target.where} stayed busy for {BUSY_WAIT_S // 3600} h: "
                                   f"{resp.text}")
            time.sleep(15)

    sync = compute.NodeSync(node, str(out)) if node is not None else None
    base = dict(run.results)
    cancelled = False
    done: list = []
    state: dict = {}
    silent_since = None
    try:
        while True:
            time.sleep(POLL_S)
            try:
                state = target.status(job_id)
                silent_since = None
            except Exception as exc:  # noqa: BLE001 - a restart of the service mid-poll
                logger.warning("video eval #%s: %s status failed: %s", run.pk, target.where, exc)
                silent_since = silent_since or time.monotonic()
                if node is not None and time.monotonic() - silent_since > NODE_UNREACHABLE_GRACE:
                    raise RuntimeError(
                        f"{node.name} stopped answering for {NODE_UNREACHABLE_GRACE // 60} min; "
                        f"resume the run once it is back (finished clips are kept)") from exc
                continue
            if sync is not None:
                sync.tick()
            progress = state.get("progress") or {}
            done = progress.get("videos_done") or done
            fields = ["frames_processed", "errors_count"]
            if _harvest(run, done, negatives):
                fields.append("results")
            this_attempt = {str(v) for v in done}
            prior, prior_errors = _frames_in(
                v for k, v in base.items() if k not in this_attempt)
            run.frames_processed = prior + int(progress.get("frames_processed") or 0)
            run.errors_count = prior_errors + int(progress.get("errors_count") or 0)
            run.save(update_fields=fields)
            if not cancelled and cancel_requested():
                target.post(f"/video_evals/{job_id}/stop")
                cancelled = True
            phase = state.get("status")
            if phase in ("ok", "error", "unknown"):
                break
    except Exception:
        if sync is not None:
            sync.collect_quietly(release_after=False)
            if _harvest(run, _local_done(out), negatives):
                run.save(update_fields=["results"])
        raise
    if sync is not None:
        # Everything, then the node's copy goes. Raises (keeping it there) if
        # the pull fails, so nothing is lost.
        sync.collect()

    if _harvest(run, (state.get("progress") or {}).get("videos_done") or done, negatives):
        run.save(update_fields=["results"])
    clip_errors = (state.get("progress") or {}).get("clip_errors") or {}
    if phase == "unknown":
        raise RuntimeError(f"{target.where} lost track of the run (it restarted?); "
                           "resume it to continue from the finished clips")
    if phase == "error" and not cancelled:
        where = "" if node is None else f" on {node.name}"
        raise RuntimeError(f"DeepStream eval failed{where} (exit {state.get('returncode')}):\n"
                           f"{(state.get('log_tail') or '')[-3000:]}")
    if cancelled:
        # A clip the stop cut short is closed valid; keep it like the trainer path does.
        for video in videos:
            key = str(video.pk)
            path = predictions_path(run, video.pk)
            if key in run.results or not path.exists():
                continue
            try:
                header, frames = read_predictions(path)
            except ValueError:
                continue
            run.results[key] = summarize_video(header, frames, run.score_threshold,
                                               negative=video.pk in negatives)
    if clip_errors:
        run.last_error = "DeepStream clip problems:\n" + "\n".join(
            f"clip {k}: {'; '.join(v)}" for k, v in list(clip_errors.items())[:20])
        run.save(update_fields=["last_error"])
    return _result(run, cancelled, started, progress=state.get("progress") or {})


def _result(run, cancelled: bool, started: float, progress: dict | None = None) -> dict:
    from videos.services.video_eval import _frames_in

    run.frames_processed, run.errors_count = _frames_in(run.results.values())
    run.save(update_fields=["results", "frames_processed", "errors_count"])
    return {
        "cancelled": cancelled,
        "videos": len(run.results),
        "frames_processed": run.frames_processed,
        "errors": run.errors_count,
        "wall_s": round(time.perf_counter() - started, 1),
        "finished_at": timezone.now(),
        "backend": "deepstream",
        "node": run.node.name if run.node_id else None,
        "fps": (progress or {}).get("fps"),
        "model": (progress or {}).get("model"),
        "precision": (progress or {}).get("precision"),
        **({key: progress[key] for key in ("pipeline", "detector", "detector_precision",
                                           "regions", "regions_inferred") if key in progress}
           if progress else {}),
    }


def tracker_yaml() -> str:
    """The NvSORT config DeepStream evals run with (``deepstream/dsrunner/nvsort.yml``),
    for download as production's ``ll-config-file``."""
    for candidate in (Path(settings.BASE_DIR).parent / "deepstream" / "dsrunner" / "nvsort.yml",
                      Path("/app/deepstream/dsrunner/nvsort.yml")):
        if candidate.is_file():
            return candidate.read_text()
    return ""


def describe(run) -> dict:
    return {"model": model_name(run) if run.trained_model_id else None,
            "url": base_url()}
