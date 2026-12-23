"""A video eval's prediction files as numpy arrays, for the analytics pages.

The alerts page re-scores every stored prediction each time a control moves.
On a big test set that is millions of frames, and reading them back from
JSON lines alone takes half a minute — far longer than the scoring. So each
clip's file is read once into columns and kept twice:

* on disk, as ``<run dir>/.arrays/<video id>.npz`` beside the ``.jsonl`` it was
  read from, stamped with that file's size and mtime so a file still being
  written by a running eval (or rewritten by a resumed one) is re-read;
* in memory, every clip of a run laid end to end (:class:`RunArrays`), a few
  runs per process.

Only what alert scoring needs stays in memory — frame index, time, failure
flag, and per box its class, confidence and (on demand) area. Box geometry is
read from a clip's ``.npz`` when something asks for it (the track table).
"""

from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

from videos.services import video_eval

#: Bumped whenever the ``.npz`` layout changes, so old caches are rebuilt.
VERSION = 1

#: Runs (× strides) kept in memory per process. The head-to-head page needs two.
RUNS_IN_MEMORY = 3

#: Per run, the eligible-peak series kept for the class / size filters asked
#: most recently.
PEAKS_IN_MEMORY = 6


def cache_path(path: Path) -> Path:
    return path.parent / ".arrays" / f"{path.stem}.npz"


def whole_second_ns(mtime_ns: int) -> int:
    """``mtime_ns`` cut to whole seconds. Cached results are keyed on file
    times, and the data machine's mount reports them in whole seconds while
    local disks give nanoseconds: comparing at full precision made every
    result scored before the move (or on a front's local cache) look stale."""
    return int(mtime_ns) // 10**9 * 10**9


def _stamp(path: Path) -> tuple[int, int]:
    st = path.stat()
    return whole_second_ns(st.st_mtime_ns), st.st_size


def _from_json(path: Path) -> dict:
    header, frames = video_eval.read_predictions(path)
    names: dict[str, int] = {}
    counts = np.zeros(len(frames), dtype=np.int32)
    cls: list[int] = []
    conf: list[float] = []
    geom: list[list[float]] = []
    tid: list[int] = []
    for i, frame in enumerate(frames):
        boxes = frame.get("b") or ()
        counts[i] = len(boxes)
        # DeepStream runs store each box's NvSORT target id (-1: not tracked).
        ids = frame.get("tid") or ()
        for j, (name, c, cx, cy, w, h) in enumerate(boxes):
            cls.append(names.setdefault(name, len(names)))
            conf.append(c)
            geom.append((cx, cy, w, h))
            tid.append(int(ids[j]) if j < len(ids) and ids[j] is not None else -1)
    return {
        "header": np.array(json.dumps(header)),
        "names": np.array(list(names), dtype=str) if names else np.zeros(0, dtype="<U1"),
        "f": np.fromiter((fr["f"] for fr in frames), dtype=np.int64, count=len(frames)),
        "t": np.fromiter((fr["t"] for fr in frames), dtype=np.float64, count=len(frames)),
        "err": np.fromiter(("error" in fr for fr in frames), dtype=bool, count=len(frames)),
        "counts": counts,
        "cls": np.asarray(cls, dtype=np.int16),
        "conf": np.asarray(conf, dtype=np.float64),
        "geom": np.asarray(geom, dtype=np.float64).reshape(-1, 4),
        "tid": np.asarray(tid, dtype=np.int64),
    }


def clip_columns(path: Path, members=None) -> dict:
    """One clip's prediction file as columns (all of them, or ``members``):
    ``header`` (dict), ``names``, ``f``, ``t``, ``err``, ``counts`` (boxes per
    frame), ``cls`` (index into ``names``), ``conf`` and ``geom`` (``[cx, cy,
    w, h]`` per box). Read from the ``.npz`` when it is current, else from the
    JSON lines, writing the ``.npz`` for next time."""
    stamp = _stamp(path)
    cached = cache_path(path)
    try:
        with np.load(cached, allow_pickle=False) as z:
            if (int(z["version"]) == VERSION and whole_second_ns(z["mtime_ns"]) == stamp[0]
                    and int(z["size"]) == stamp[1]):
                return _decode({k: _member(z, k) for k in (members or _MEMBERS)})
    except (OSError, KeyError, ValueError):
        pass
    columns = _from_json(path)
    try:
        cached.parent.mkdir(exist_ok=True)
        tmp = cached.with_name(f"{cached.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npz")
        np.savez(tmp, version=VERSION, mtime_ns=stamp[0], size=stamp[1], **columns)
        tmp.replace(cached)
    except OSError:
        pass
    return _decode({k: columns[k] for k in (members or _MEMBERS)})


_MEMBERS = ("header", "names", "f", "t", "err", "counts", "cls", "conf", "geom")


def _member(z, key: str):
    # ``tid`` came after VERSION 1's caches were written: a cache without it is
    # of a file with no tracker ids (every DeepStream run's cache has it), so
    # it reads as "untracked" rather than as a reason to re-read the JSON.
    if key == "tid" and key not in z.files:
        return np.full(len(z["cls"]), -1, dtype=np.int64)
    return z[key]


def _decode(columns: dict) -> dict:
    if "header" in columns:
        columns["header"] = json.loads(str(columns["header"]))
    if "names" in columns:
        columns["names"] = [str(n) for n in columns["names"]]
    return columns


class RunArrays:
    """Every clip of a run, laid end to end.

    Per frame (``F``): ``f`` frame index, ``t`` seconds, ``err`` failed,
    ``clip`` position of its clip in :attr:`clips`. Per box (``B``, frame-major):
    ``cls`` (into :attr:`names`), ``conf``; ``off[i]:off[i+1]`` are frame
    ``i``'s boxes. Per clip: ``first[c]:last[c] + 1`` are its frames.
    """

    def __init__(self, clips: list[tuple[int, Path]], stride: int | None = None):
        self.video_ids: list[int] = []
        self.paths: list[Path] = []
        self.headers: list[dict] = []
        self.names: list[str] = []
        index: dict[str, int] = {}
        fs, ts, errs, counts, cls, confs = [], [], [], [], [], []
        present: list[np.ndarray] = []
        for video_id, path in clips:
            c = clip_columns(path, ("header", "names", "f", "t", "err", "counts", "cls", "conf"))
            header, f, t, err, n, k, conf = (c["header"], c["f"], c["t"], c["err"],
                                              c["counts"], c["cls"], c["conf"])
            remap = np.asarray([index.setdefault(name, len(index)) for name in c["names"]],
                               dtype=np.int16)
            k = remap[k] if len(k) else k.astype(np.int16)
            if stride and stride != int(header.get("stride") or 1):
                # As video_analytics.load thins them: the frames a run at
                # ``stride`` would have scored.
                header = {**header, "stride": stride}
                keep = f % stride == 0
                box_keep = np.repeat(keep, n)
                f, t, err, n, k, conf = f[keep], t[keep], err[keep], n[keep], k[box_keep], conf[box_keep]
            self.video_ids.append(video_id)
            self.paths.append(path)
            self.headers.append(header)
            fs.append(f), ts.append(t), errs.append(err), counts.append(n)
            cls.append(k), confs.append(conf)
            present.append(np.unique(k))
        self.names = list(index)
        sizes = np.asarray([len(f) for f in fs], dtype=np.int64)
        self.first = np.concatenate(([0], np.cumsum(sizes)[:-1])) if len(sizes) else sizes
        self.last = self.first + sizes - 1
        self.sizes = sizes
        cat = (lambda parts, dtype: np.concatenate(parts).astype(dtype, copy=False)
               if parts else np.zeros(0, dtype))
        self.f = cat(fs, np.int64)
        self.t = cat(ts, np.float64)
        self.err = cat(errs, bool)
        n = cat(counts, np.int64)
        self.off = np.concatenate(([0], np.cumsum(n)))
        self.cls = cat(cls, np.int16)
        self.conf = cat(confs, np.float64)
        self.clip = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
        self.present = present
        self._area = None
        self._tracks = None
        self._ends = None
        self._peaks: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self):
        return len(self.f)

    def interval(self, c: int) -> float:
        header = self.headers[c]
        fps = header.get("fps") or 0.0
        return header.get("stride", 1) / fps if fps else 0.0

    def box_frame(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.f), dtype=np.int64), np.diff(self.off))

    def area(self) -> np.ndarray:
        """``w × h`` per box, read from the clips' geometry the first time a
        size filter asks for it."""
        with self._lock:
            if self._area is None:
                parts = []
                for c, path in enumerate(self.paths):
                    geom = self.geometry(c)
                    parts.append(geom[:, 2] * geom[:, 3])
                self._area = (np.concatenate(parts) if parts else np.zeros(0))
            return self._area

    def tracks(self) -> np.ndarray:
        """Per box, a run-wide id of the NvSORT target it was associated with
        (``clip << 32 | target id``), -1 where it was not tracked -- read from
        the clips' caches the first time per-track alerting asks."""
        with self._lock:
            if self._tracks is None:
                parts = []
                for c, path in enumerate(self.paths):
                    cols = clip_columns(path, ("f", "counts", "tid"))
                    tid = cols["tid"]
                    if len(cols["f"]) != self.sizes[c]:
                        stride = self.headers[c].get("stride")
                        tid = tid[np.repeat(cols["f"] % stride == 0, cols["counts"])]
                    parts.append(np.where(tid >= 0, (np.int64(c) << 32) | tid, -1))
                self._tracks = (np.concatenate(parts) if parts
                                else np.zeros(0, dtype=np.int64))
            return self._tracks

    def tracked(self) -> bool:
        """Whether any clip was scored with a tracker (a DeepStream run)."""
        return any(h.get("backend") == "deepstream" and h.get("tracker") for h in self.headers)

    def geometry(self, c: int) -> np.ndarray:
        """``[cx, cy, w, h]`` per box of clip ``c`` (its boxes in this layout's order)."""
        cols = clip_columns(self.paths[c], ("f", "counts", "geom"))
        geom = cols["geom"]
        stride = self.headers[c].get("stride")
        if len(cols["f"]) != self.sizes[c]:
            keep = np.repeat(cols["f"] % stride == 0, cols["counts"])
            geom = geom[keep]
        return geom

    def ends(self) -> np.ndarray:
        """Per frame, ``round(t + scored-frame interval, 4)`` — where an alert
        whose last firing frame this is ends, exactly as
        :func:`video_analytics.events` rounds it."""
        with self._lock:
            if self._ends is None:
                interval = np.repeat(
                    np.asarray([self.interval(c) for c in range(len(self.sizes))]), self.sizes)
                raw = self.t + interval
                out = np.round(raw, 4)
                # numpy rounds via ×10⁴, Python's round() on the exact binary
                # value; they can disagree only next to a tie, so those few
                # are handed to Python.
                scaled = raw * 1e4
                near = np.flatnonzero(np.abs(scaled - np.floor(scaled) - 0.5) < 1e-6)
                for i in near.tolist():
                    out[i] = round(float(raw[i]), 4)
                self._ends = out
            return self._ends

    def peaks(self, classes, min_area: float) -> np.ndarray:
        """Per frame, the best confidence among boxes passing the class and
        size filters; 0 for none — :func:`video_analytics.eligible_peaks`."""
        key = (classes, float(min_area))
        with self._lock:
            hit = self._peaks.get(key)
            if hit is not None:
                self._peaks.move_to_end(key)
                return hit
        values = self.conf.copy()
        mask = values > 0
        if classes is not None:
            wanted = [i for i, name in enumerate(self.names) if name in classes]
            mask &= np.isin(self.cls, np.asarray(wanted, dtype=np.int16))
        if min_area > 0:
            mask &= self.area() >= min_area
        values[~mask] = 0.0
        out = np.zeros(len(self.f))
        starts = self.off[:-1]
        has = np.flatnonzero(self.off[1:] > starts)
        if len(has):
            out[has] = np.maximum.reduceat(values, starts[has])
        with self._lock:
            self._peaks[key] = out
            while len(self._peaks) > PEAKS_IN_MEMORY:
                self._peaks.popitem(last=False)
        return out


_runs: OrderedDict = OrderedDict()
_runs_lock = threading.Lock()
_building: dict = {}


def run_arrays(run, clips: list[tuple[int, Path]], stride: int | None = None) -> RunArrays:
    """:class:`RunArrays` for ``clips`` of ``run`` (``video_analytics.clip_files``),
    from memory while none of their files changed."""
    stride = int(stride) if stride else None
    key = (run.pk, str(video_eval.run_dir(run)), stride,
           tuple((vid, *_stamp(path)) for vid, path in clips))
    with _runs_lock:
        hit = _runs.get(key)
        if hit is not None:
            _runs.move_to_end(key)
            return hit
        # One build per key at a time: the page asks for the report, the rule
        # comparison and the search together, and they all want the same arrays.
        lock = _building.setdefault(key, threading.Lock())
    with lock:
        with _runs_lock:
            hit = _runs.get(key)
            if hit is not None:
                return hit
        built = RunArrays(clips, stride)
        with _runs_lock:
            for old in [k for k in _runs if k[:3] == key[:3]]:
                del _runs[old]  # an older state of the same files
            _runs[key] = built
            while len(_runs) > RUNS_IN_MEMORY:
                _runs.popitem(last=False)
            _building.pop(key, None)
        return built


def warm(run) -> None:
    """Write every clip's ``.npz`` (e.g. when a run finishes), so the first
    visit to its analytics does not pay for reading the JSON."""
    for key in run.results or {}:
        path = video_eval.predictions_path(run, int(key))
        if path.is_file():
            clip_columns(path, ("f",))
