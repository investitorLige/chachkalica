"""Write a synthetic image run in the format Chackalica reads. Standard library only.

Copy this one file next to your generation scripts. A run is a folder holding the
images plus two manifest files:

    <run>/run.json       what the run was (written by close())
    <run>/frames.jsonl   one line per image (appended by frame())

Typical use, at the end of a generate + score script::

    from chk_synth import RunWriter

    with RunWriter("delivery/07.12.2026_aimed_100",
                   title="One hundred aimed frames",
                   summary="The round 8 recipe across all eight spaces: ...",
                   scenario="aimed", round=8,
                   generator={"model": "z_image_turbo_nvfp4", "label": "Z-Image Turbo",
                              "lora": None, "steps": 8, "cfg": 1.0,
                              "width": 2048, "height": 1168, "seed": 20261207},
                   detector={"name": "detector_a", "weights": "best_ckpt.pth",
                             "threshold": 0.35, "classes": ["gun"], "script": "detector_a.py"},
                   band={"metric": "target_height_pct", "min": 20, "max": 45,
                         "label": "target height", "unit": "%"},
                   dimensions=["weapon", "aim", "scene"],
                   source={"script": "probe/scripts/aimed100.py"}) as run:
        for f in frames:
            run.frame(
                file=f"images/{f.name}.png",
                attrs={"scene": f.scene, "people": f.people, "weapon": f.weapon,
                       "pose": f.pose, "aim": "lowered" if f.low else "raised"},
                metrics={"target_height_pct": f.height_pct},
                detections=[{"cls": "gun", "conf": d.conf, "box": [d.x1, d.y1, d.x2, d.y2]}
                            for d in f.dets],          # pixels, x1 y1 x2 y2
                prompt=f.prompt, seed=f.seed,
            )
        run.notes = "markdown: what the numbers mean, what to try next"

Re-running a script on the same folder starts frames.jsonl over. Check a folder
by hand with::

    python chk_synth.py validate delivery/07.12.2026_aimed_100

The full field list is in chachkalica/docs/synthetic-runs.md.

**Launched from Chackalica** (through ``chk_runner.py``), generation and scoring
are two separate scripts. Generation writes the frames unscored; a scoring can
then be run on that set as often as you like, with any detector:

    job = load_job()                                # the params Chackalica sent
    with RunWriter.from_job(job) as run:            # scored=False: no detections yet
        for i, f in enumerate(job["frames"]):       # already expanded from the template
            image = generate(f["prompt"], f["negative_prompt"], f["seed"], **job["generator"])
            image.save(Path(job["run_dir"]) / "images" / f"{f['id']}.png")
            run.frame(file=f"images/{f['id']}.png", id=f["id"], attrs=f["attrs"],
                      prompt=f["prompt"], negative_prompt=f["negative_prompt"], seed=f["seed"])
            progress(i + 1, len(job["frames"]))

    job = load_job()
    with ScoreWriter.from_job(job) as sc:
        for i, f in enumerate(sc.frames):
            sc.score(f["id"], detections=detect(f["path"], job["detector"]))
            progress(i + 1, len(sc.frames))

chk_generate.py and chk_score.py are complete templates of both.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

SCHEMA = "chk.synth/1"
RUN_FILE = "run.json"
FRAMES_FILE = "frames.jsonl"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _box(raw: Any) -> List[float]:
    box = [float(v) for v in raw]
    if len(box) != 4:
        raise ValueError(f"a box is [x1, y1, x2, y2], got {raw!r}")
    x1, y1, x2, y2 = box
    if x2 < x1 or y2 < y1:
        raise ValueError(f"box {raw!r} has x2 < x1 or y2 < y1 (it must be x1 y1 x2 y2, not x y w h)")
    return box


class RunWriter:
    """Builds one run folder. Use as a context manager, or call close() yourself."""

    def __init__(self, folder: str | os.PathLike, *, title: str, summary: str = "",
                 notes: str = "", scenario: str = "", round: Optional[int] = None,
                 tags: Iterable[str] = (), generator: Optional[Dict[str, Any]] = None,
                 detector: Optional[Dict[str, Any]] = None, known_at: float = 0.85,
                 band: Optional[Dict[str, Any]] = None, dimensions: Iterable[str] = (),
                 cast: Optional[Dict[str, Any]] = None, source: Optional[Dict[str, Any]] = None,
                 links: Iterable[Dict[str, str]] = (), parent: str = "",
                 created: Optional[str] = None, scored: bool = True):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.meta: Dict[str, Any] = {
            "schema": SCHEMA,
            "title": title,
            "created": created or _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "summary": summary,
            "scenario": scenario,
            "round": round,
            "tags": list(tags),
            "generator": generator or {},
            "detector": detector or {},
            "thresholds": {"known": known_at},
            "band": band or {},
            "dimensions": list(dimensions),
            "cast": cast or {},
            "source": {"folder": self.folder.name, **(source or {})},
            "links": list(links),
            "parent": parent,
            # False: the frames carry no detections yet; Chackalica shows them as
            # "not scored" until a ScoreWriter scores the run.
            "scored": bool(scored),
        }
        self.notes = notes
        self._started = time.monotonic()
        self._ids: set = set()
        self.failures = 0
        self._frames = (self.folder / FRAMES_FILE).open("w", encoding="utf-8")

    @classmethod
    def from_job(cls, job: Dict[str, Any], **overrides: Any) -> "RunWriter":
        """A writer for a generation launched from Chackalica: the run's folder,
        title, recipe and generator settings all come from the job, unscored."""
        run = job.get("run") or {}
        prompt = job.get("prompt") or {}
        kwargs: Dict[str, Any] = dict(
            title=run.get("title") or job.get("folder") or "untitled run",
            summary=run.get("summary") or "", scenario=run.get("scenario") or "",
            round=run.get("round"), tags=run.get("tags") or (),
            generator=job.get("generator") or {},
            dimensions=prompt.get("dimensions") or list((prompt.get("attributes") or {}).keys()),
            parent=run.get("parent") or "",
            source={"job": job.get("job_id"), "launched_from": "chackalica",
                    "template": prompt.get("template") or "", "mode": prompt.get("mode") or ""},
            scored=False,
        )
        kwargs.update(overrides)
        return cls(job["run_dir"], **kwargs)

    # -- frames ---------------------------------------------------------------

    def frame(self, *, file: str, attrs: Optional[Dict[str, Any]] = None,
              metrics: Optional[Dict[str, float]] = None,
              detections: Iterable[Dict[str, Any]] = (),
              labels: Iterable[Dict[str, Any]] = (), score: Optional[float] = None,
              id: Optional[str] = None, prompt: str = "", negative_prompt: str = "",
              seed: Optional[int] = None, width: Optional[int] = None,
              height: Optional[int] = None, failed: bool = False, error: str = "",
              extra: Optional[Dict[str, Any]] = None) -> None:
        """One image. ``file`` is relative to the run folder.

        ``detections``: what the detector found, each ``{"cls", "conf", "box"}``
        with ``box`` = [x1, y1, x2, y2] in pixels. Leave it empty for a miss.
        ``labels``: boxes known to be right (from the generator's own layout,
        or checked by hand), same shape without ``conf``. Chackalica uses them
        instead of the detections as the starting labels when it migrates.
        ``score``: only if your score is not simply the best detection.
        ``failed``: the generation failed; ``file`` may not exist.
        """
        fid = id or Path(file).stem
        if fid in self._ids:
            raise ValueError(f"frame id {fid!r} used twice")
        self._ids.add(fid)
        if failed:
            self.failures += 1
        elif not (self.folder / file).is_file():
            raise FileNotFoundError(f"{self.folder / file} does not exist")
        rec: Dict[str, Any] = {
            "id": fid,
            "file": file,
            "attrs": attrs or {},
            "metrics": metrics or {},
            "detections": [
                {"cls": str(d.get("cls", "")), "conf": float(d["conf"]), "box": _box(d["box"])}
                for d in detections
            ],
        }
        if labels:
            rec["labels"] = [{"cls": str(l.get("cls", "")), "box": _box(l["box"])} for l in labels]
        for key, value in (("score", score), ("prompt", prompt), ("negative_prompt", negative_prompt),
                           ("seed", seed), ("width", width), ("height", height),
                           ("error", error), ("extra", extra)):
            if value not in (None, "", {}):
                rec[key] = value
        if failed:
            rec["failed"] = True
        self._frames.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._frames.flush()

    # -- finish ---------------------------------------------------------------

    def close(self, *, duration_s: Optional[float] = None) -> Path:
        """Write run.json. The run only shows up in Chackalica once this exists."""
        if self._frames.closed:
            return self.folder / RUN_FILE
        self._frames.close()
        self.meta["notes"] = self.notes
        self.meta["timing"] = {
            "duration_s": round(duration_s if duration_s is not None else time.monotonic() - self._started, 1),
            "failures": self.failures,
        }
        _write_atomic(self.folder / RUN_FILE, json.dumps(self.meta, indent=2, ensure_ascii=False) + "\n")
        return self.folder / RUN_FILE

    def __enter__(self) -> "RunWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:  # leave no run.json behind a crashed script: Chackalica would show half a run
            self._frames.close()


# ── launched jobs ────────────────────────────────────────────────────────────


def load_job(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    """The params of the job this script runs for.

    Read from ``--params <file>`` on the command line, else from ``CHK_PARAMS``
    (both set by chk_runner.py). Always carries ``kind``, ``folder``,
    ``run_dir`` and ``job_id``; the rest is described in docs/synthetic-runs.md.
    """
    argv = sys.argv[1:] if argv is None else argv
    path = None
    for i, arg in enumerate(argv):
        if arg == "--params" and i + 1 < len(argv):
            path = argv[i + 1]
        elif arg.startswith("--params="):
            path = arg.split("=", 1)[1]
    path = path or os.environ.get("CHK_PARAMS")
    if not path:
        raise SystemExit("no job params: run me through chk_runner.py, or pass --params <params.json>")
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    global _PROGRESS_FILE
    _PROGRESS_FILE = job.get("progress_file") or _PROGRESS_FILE
    return job


_PROGRESS_FILE: Optional[str] = None
_progress_last = 0.0


def progress(done: int, total: Optional[int] = None, message: str = "", *, force: bool = False) -> None:
    """Tell Chackalica how far the job got. Cheap: writes at most twice a second."""
    global _progress_last
    path = _PROGRESS_FILE or (os.path.join(os.environ["CHK_JOB_DIR"], "progress.json")
                              if os.environ.get("CHK_JOB_DIR") else None)
    if not path:
        return
    now = time.monotonic()
    if not force and now - _progress_last < 0.5 and not (total and done >= total):
        return
    _progress_last = now
    try:
        _write_atomic(Path(path), json.dumps({"done": done, "total": total, "message": message,
                                              "at": time.time()}) + "\n")
    except OSError:
        pass


def write_result(job: Dict[str, Any], **result: Any) -> None:
    """A training's outcome for Chackalica, e.g. ``write_result(job, file="x.safetensors", trigger="cctvframe")``.

    ``file`` is the name a generation passes as its LoRA (as ComfyUI lists it). The
    runner marks a training failed if this was never called.
    """
    path = job.get("result_file") or os.path.join(job.get("job_dir") or os.environ["CHK_JOB_DIR"], "result.json")
    _write_atomic(Path(path), json.dumps({**result, "at": time.time()}, ensure_ascii=False) + "\n")


class ScoreWriter:
    """Score (or re-score) a run that already exists, without touching its images.

    ``frames`` lists the run's frames as written (each with ``path``, the image's
    absolute path). Call ``score()`` once per frame you scored; frames you skip
    keep whatever they had. ``close()`` replaces frames.jsonl, records the
    detector, thresholds and band in run.json, and keeps a copy of this scoring
    under ``scorings/<time>_<detector>/`` so earlier scorings are not lost.
    """

    def __init__(self, folder: str | os.PathLike, *, detector: Dict[str, Any],
                 known_at: float = 0.85, band: Optional[Dict[str, Any]] = None,
                 job_id: Optional[str] = None):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / RUN_FILE).read_text(encoding="utf-8"))
        self.detector = dict(detector or {})
        self.known_at = float(known_at)
        self.band = band
        self.job_id = job_id
        self.frames: List[Dict[str, Any]] = []
        for line in (self.folder / FRAMES_FILE).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                rec.setdefault("id", Path(str(rec.get("file", ""))).stem)
                rec["path"] = str(self.folder / rec["file"])
                self.frames.append(rec)
        self._by_id = {f["id"]: f for f in self.frames}
        self.scored = 0
        self._started = time.monotonic()
        self._closed = False

    @classmethod
    def from_job(cls, job: Dict[str, Any]) -> "ScoreWriter":
        return cls(job["run_dir"], detector=job.get("detector") or {},
                   known_at=float(job.get("known_at") or 0.85), band=job.get("band") or None,
                   job_id=job.get("job_id"))

    def score(self, frame_id: str, *, detections: Iterable[Dict[str, Any]] = (),
              metrics: Optional[Dict[str, float]] = None, score: Optional[float] = None,
              labels: Optional[Iterable[Dict[str, Any]]] = None) -> None:
        """One frame's result. ``detections`` as in RunWriter.frame (pixels, x1 y1 x2 y2)."""
        rec = self._by_id.get(frame_id)
        if rec is None:
            raise KeyError(f"no frame {frame_id!r} in {self.folder}")
        rec["detections"] = [{"cls": str(d.get("cls", "")), "conf": float(d["conf"]), "box": _box(d["box"])}
                             for d in detections]
        if metrics:
            rec["metrics"] = {**(rec.get("metrics") or {}), **metrics}
        if score is not None:
            rec["score"] = float(score)
        else:
            rec.pop("score", None)
        if labels is not None:
            rec["labels"] = [{"cls": str(l.get("cls", "")), "box": _box(l["box"])} for l in labels]
        self.scored += 1

    def close(self) -> Path:
        if self._closed:
            return self.folder / RUN_FILE
        self._closed = True
        text = "".join(json.dumps({k: v for k, v in f.items() if k != "path"}, ensure_ascii=False) + "\n"
                       for f in self.frames)
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        name = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(self.detector.get("name") or "detector"))
        keep = self.folder / "scorings" / f"{stamp}_{name}"
        keep.mkdir(parents=True, exist_ok=True)
        entry = {"at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                 "detector": self.detector, "known_at": self.known_at, "band": self.band,
                 "job": self.job_id, "frames": len(self.frames), "scored": self.scored,
                 "duration_s": round(time.monotonic() - self._started, 1),
                 "folder": str(keep.relative_to(self.folder))}
        _write_atomic(keep / FRAMES_FILE, text)
        _write_atomic(keep / "scoring.json", json.dumps(entry, indent=2, ensure_ascii=False) + "\n")
        _write_atomic(self.folder / FRAMES_FILE, text)
        self.meta["detector"] = self.detector
        self.meta["thresholds"] = {**(self.meta.get("thresholds") or {}), "known": self.known_at}
        if self.band:
            self.meta["band"] = self.band
        self.meta["scored"] = True
        self.meta["scorings"] = [*(self.meta.get("scorings") or []), entry]
        _write_atomic(self.folder / RUN_FILE, json.dumps(self.meta, indent=2, ensure_ascii=False) + "\n")
        return self.folder / RUN_FILE

    def __enter__(self) -> "ScoreWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()  # a crashed scoring leaves the run exactly as it was


# ── checking a folder ────────────────────────────────────────────────────────


def validate(folder: str | os.PathLike) -> List[str]:
    """Problems with a run folder, as readable lines. Empty means Chackalica can read it."""
    folder = Path(folder)
    problems: List[str] = []
    run_file, frames_file = folder / RUN_FILE, folder / FRAMES_FILE
    if not run_file.is_file():
        problems.append(f"no {RUN_FILE}")
    else:
        try:
            meta = json.loads(run_file.read_text(encoding="utf-8"))
        except ValueError as exc:
            problems.append(f"{RUN_FILE} does not parse: {exc}")
            meta = {}
        if meta and not meta.get("title"):
            problems.append(f"{RUN_FILE} has no title")
        if meta and meta.get("schema") not in (None, SCHEMA):
            problems.append(f"{RUN_FILE} schema {meta.get('schema')!r}, expected {SCHEMA!r}")
    if not frames_file.is_file():
        problems.append(f"no {FRAMES_FILE}")
        return problems
    ids = set()
    for n, line in enumerate(frames_file.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError as exc:
            problems.append(f"{FRAMES_FILE}:{n} does not parse: {exc}")
            continue
        fid = rec.get("id") or Path(str(rec.get("file", ""))).stem
        if not rec.get("file"):
            problems.append(f"{FRAMES_FILE}:{n} has no file")
        elif not rec.get("failed") and not (folder / rec["file"]).is_file():
            problems.append(f"{FRAMES_FILE}:{n} names {rec['file']}, which does not exist")
        if fid in ids:
            problems.append(f"{FRAMES_FILE}:{n} repeats id {fid!r}")
        ids.add(fid)
        for key in ("detections", "labels"):
            for d in rec.get(key) or []:
                try:
                    _box(d.get("box") or [])
                except (TypeError, ValueError) as exc:
                    problems.append(f"{FRAMES_FILE}:{n} {key}: {exc}")
    if not ids:
        problems.append(f"{FRAMES_FILE} has no frames")
    return problems


def main(argv: List[str]) -> int:
    if len(argv) != 3 or argv[1] != "validate":
        print("usage: python chk_synth.py validate <run folder>", file=sys.stderr)
        return 2
    problems = validate(argv[2])
    for p in problems:
        print(p)
    if not problems:
        print("ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
