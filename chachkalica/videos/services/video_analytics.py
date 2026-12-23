"""Alerts and false alarms, computed from a video eval's stored predictions.

A deployed model does not score frames, it raises alerts: a detection has to
persist before anyone is paged, and one incident is one page however many
frames it spans. So this module turns the per-frame predictions
:mod:`videos.services.video_eval` wrote into **alert events** under a rule, and
on clips marked negative — where nothing should ever fire — counts those events
as false alarms per hour.

The rule, all of it adjustable on the report without running the model again:

* a scored frame is **positive** when it holds a box of one of the chosen
  classes at confidence ``>= conf`` covering at least ``min_area`` of the frame;
* a frame **fires** when at least ``k`` of the last ``n`` scored frames
  (itself included) are positive — ``n`` counts scored frames, so its span in
  seconds is ``n × stride / fps``;
* consecutive firing frames are one **event**, from the first firing frame to
  the last plus one scored-frame interval; events closer than ``gap`` seconds
  merge.

A frame the model failed on is a scored instant with no answer: it is never
positive, so an outage reads as quiet rather than as an alert.

**Per tracked object** (``Rule.per_track``, DeepStream runs only): k of n is
counted per NvSORT target instead of per frame. A *hit* is a box the tracker
associated with a target, passing the class, size and confidence filters; the
frame fires while some one target has at least k hits among the last n scored
frames. Firing stretches of all targets are merged, and from there events,
incidents and false alarms are scored exactly as above. So scattered one-off
boxes in different places no longer add up to an alert; one object staying in
view does.

**Against labels** (``gt=<annotator>``: the tracks synced by
:mod:`videos.services.video_labels`), two more accountings appear:

* **incidents** — the spans of a clip where at least one labelled object of
  the rule's classes is on screen, with gaps up to the rule's merge gap closed
  (an object stepping out of frame for a moment is one incident, the same way
  two alerts a moment apart are one page). An incident is **caught** when an
  alert overlaps it; its **time to detect** is how long after it began the
  first overlapping alert fired (0 when one was already up). An alert that
  overlaps no incident is a **false alarm**, so a labelled clip's quiet stretches
  count toward false alarms per hour alongside the negative clips. Alerts say
  "something is there", not which object, so an alert of any rule class
  catches an incident of any rule class;
* **tracks** — each labelled object scored on the frames it is visible in: a
  frame finds it when a prediction of its class at the rule's confidence
  overlaps it at IoU ≥ the rule's (0.5 by default; greedy by score within the frame, so two objects
  cannot share one box). Per track: the share of its frames found, how long
  after it appeared it was first found, how many times it was lost and found
  again, and the longest stretch it went unfound after that.

Confidence is the one knob a sweep varies, and it is the only one that does
not change a frame's *eligible peak* — the best confidence among the boxes
that pass the class and size filters. That peak is computed once per frame and
every threshold is then a comparison against it, so the false-alarm curve over
the whole confidence range costs one pass over the boxes.
"""

from __future__ import annotations

from bisect import bisect_left
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from videos.services import video_eval, video_labels

#: Confidences the false-alarm sweep is drawn at (plus the floor and the
#: current threshold). 0.05 apart is finer than anyone tunes an alert to.
SWEEP_STEP = 0.05

#: IoU a prediction needs with a labelled box to count as finding it, unless
#: the reader moves the page's IoU slider (``Rule.iou``).
TRACK_IOU = 0.5

#: Timeline series are max-pooled down to this many points: a strip a thousand
#: pixels wide cannot show more, and max (not mean) keeps a one-frame spike —
#: exactly the thing a false-alarm review is looking for — visible.
TIMELINE_POINTS = 1200


@dataclass(frozen=True)
class Rule:
    conf: float = 0.5
    k: int = 1
    n: int = 1
    gap: float = 0.0
    min_area: float = 0.0
    #: Overlap a box needs with a labelled one to find it (tracks only: alerts
    #: and incidents are matched in time, not space).
    iou: float = TRACK_IOU
    #: ``None`` = every class.
    classes: frozenset | None = field(default=None)
    #: Count k of n per tracked object rather than per frame (needs a run with
    #: tracker ids: DeepStream).
    per_track: bool = False

    def window_s(self, stride: int, fps: float) -> float | None:
        return round(self.n * stride / fps, 3) if fps else None


def single_frame(run) -> bool:
    """Whether every alert of this run is one frame: ``1 of 1``.

    A VLM answers about once a second, so a window of several of its answers
    is several seconds of footage — not a debounce anyone would deploy. Its
    rules are fixed to ``k = n = 1`` and only the confidence (and merge gap,
    class and size filters) are tuned."""
    return getattr(run, "model_source", None) == getattr(run, "VLM", object())


def fit_rule(run, rule: Rule) -> Rule:
    """``rule`` as ``run`` can use it: ``1 of 1`` on a :func:`single_frame` run."""
    from dataclasses import replace

    return replace(rule, k=1, n=1) if single_frame(run) else rule


def parse_rule(params, *, default_conf: float) -> tuple[Rule | None, str | None]:
    """A :class:`Rule` from query parameters; ``(None, message)`` on nonsense."""
    def number(name, cast, default, low, high):
        raw = (params.get(name) or "").strip()
        if not raw:
            return default
        try:
            value = cast(raw)
        except ValueError:
            return None
        return value if low <= value <= high else None

    conf = number("conf", float, default_conf, 0.0, 1.0)
    k = number("k", int, 1, 1, 1000)
    n = number("n", int, 1, 1, 1000)
    gap = number("gap", float, 0.0, 0.0, 3600.0)
    min_area = number("min_area", float, 0.0, 0.0, 1.0)
    iou = number("iou", float, TRACK_IOU, 0.05, 0.95)
    for name, value in (("conf", conf), ("k", k), ("n", n), ("gap", gap),
                        ("min_area", min_area), ("iou", iou)):
        if value is None:
            return None, f"Invalid {name}."
    if k > n:
        return None, "k must not exceed n."
    raw_classes = (params.get("classes") or "").strip()
    classes = (frozenset(c for c in raw_classes.split(",") if c)
               if raw_classes else None)
    return Rule(conf=conf, k=k, n=n, gap=gap, min_area=min_area, iou=iou,
                classes=classes, per_track=(params.get("count") or "") == "tracks"), None


def track_problem(run, rule: Rule) -> str | None:
    """Why ``rule`` cannot be scored on ``run`` (per track on a run without
    tracker ids), or None."""
    if not rule.per_track:
        return None
    if single_frame(run):
        return "A VLM run has no boxes to track."
    if getattr(run, "backend", None) != "deepstream":
        return ("This run has no tracker ids: it ran on the trainer. Run the model on "
                "DeepStream to count k of n per tracked object.")
    return None


# ------------------------------------------------------------------- loading
@lru_cache(maxsize=64)
def _load(path: str, mtime_ns: int) -> tuple[dict, list[dict]]:
    # Keyed on mtime so a file still being written by a running eval is
    # re-read rather than served stale.
    return video_eval.read_predictions(Path(path))


#: The frame stride the current request scores at, when it is not the run's
#: own -- see :func:`scored_at`. A context variable rather than a parameter
#: because every reader of a clip goes through :func:`load`, and threading a
#: stride through each of them would be the same edit in a dozen places.
_score_stride: ContextVar[int | None] = ContextVar("video_score_stride", default=None)


def load(path: Path) -> tuple[dict, list[dict]]:
    header, frames = _load(str(path), path.stat().st_mtime_ns)
    target = _score_stride.get()
    if target and target != int(header.get("stride") or 1):
        # Thinned to the frames a run at ``target`` would have scored: frame
        # indices are multiples of the run's own stride from 0, so those that
        # are also multiples of ``target`` are exactly that run's frames.
        header = {**header, "stride": target}
        frames = [frame for frame in frames if frame["f"] % target == 0]
    return header, frames


class StrideView:
    """A run seen as if it had scored every ``frame_stride``-th frame. Every
    attribute but the stride is the run's own; the frames themselves are
    thinned by :func:`load` while :func:`scored_at` is active."""

    def __init__(self, run, stride: int):
        self._run = run
        self.frame_stride = stride

    def __getattr__(self, name):
        return getattr(self._run, name)


def stride_problem(stride: int | None, *runs) -> str | None:
    """Why ``stride`` cannot be scored for ``runs``, or None when it can."""
    if not stride:
        return None
    if stride < 1:
        return "The stride must be a whole number of frames, 1 or more."
    for run in runs:
        own = int(run.frame_stride or 1)
        if stride % own:
            return (f"Run #{run.pk} scored every {own} frame(s), so it can be scored at a "
                    f"multiple of {own} only — not every {stride}.")
    return None


@contextmanager
def scored_at(stride: int | None, *runs):
    """``runs`` as :class:`StrideView` s at ``stride`` for the block, their clips
    thinned to match -- so two runs that ran at different strides can be put
    on the same footing, and one run can be asked what a sparser deployment
    would have caught. Yields the runs unchanged when ``stride`` is None."""
    if not stride:
        yield runs
        return
    token = _score_stride.set(int(stride))
    try:
        yield tuple(StrideView(run, int(stride)) for run in runs)
    finally:
        _score_stride.reset(token)


def parse_stride(params) -> tuple[int | None, str | None]:
    raw = (params.get("stride") or "").strip()
    if not raw:
        return None, None
    if not raw.isdigit() or int(raw) < 1:
        return None, "stride must be a whole number of frames, 1 or more."
    return int(raw), None


def clip_index(run) -> list[dict]:
    """``[{"video_id", "name", "negative", "fps"}]`` -- what the clip filter offers."""
    out = []
    for key, entry in (run.results or {}).items():
        out.append({"video_id": int(key), "name": entry.get("name") or f"clip {key}",
                    "negative": bool(entry.get("negative")), "fps": entry.get("fps")})
    out.sort(key=lambda c: (c["negative"], c["name"].lower()))
    return out


def clip_filter(run, params) -> tuple[set[int] | None, str | None]:
    """The clips ``params`` narrows the page to, ANDed, or ``(None, None)`` for all.

    ``clips=12,15`` names clips by id; ``clip_q=pistol|PAH1`` keeps clips whose
    name contains any of the ``|``-separated parts (case-insensitive);
    ``clip_kind=positive`` / ``negative`` keeps one side of the negative mark.
    """
    raw_ids = (params.get("clips") or "").strip()
    query = (params.get("clip_q") or "").strip()
    kind = (params.get("clip_kind") or "").strip()
    if not (raw_ids or query or kind):
        return None, None
    if kind not in ("", "positive", "negative"):
        return None, "clip_kind must be positive or negative."
    keep = {c["video_id"]: c for c in clip_index(run)}
    if raw_ids:
        try:
            wanted = {int(part) for part in raw_ids.split(",") if part.strip()}
        except ValueError:
            return None, "clips must be a comma-separated list of clip ids."
        keep = {vid: c for vid, c in keep.items() if vid in wanted}
    if query:
        parts = [part.strip().lower() for part in query.split("|") if part.strip()]
        keep = {vid: c for vid, c in keep.items()
                if any(part in c["name"].lower() for part in parts)}
    if kind:
        negative = kind == "negative"
        keep = {vid: c for vid, c in keep.items() if c["negative"] == negative}
    if not keep:
        return None, "No clip of this run matches that filter."
    return set(keep), None


def clip_files(run) -> list[tuple[int, Path]]:
    """``(video id, prediction file)`` for every clip the run has a file for,
    in the order the run scored them."""
    out = []
    base = video_eval.run_dir(run)  # one settings lookup, not one per clip
    for key in run.results:
        path = base / f"{int(key)}.jsonl"  # video_eval.predictions_path
        if path.is_file():
            out.append((int(key), path))
    return out


# -------------------------------------------------------------------- events
def eligible_peaks(frames: list[dict], rule: Rule) -> list[float]:
    """Per scored frame, the best confidence among boxes passing the rule's
    class and size filters; 0 for none, and for a frame the model failed on."""
    peaks = []
    for frame in frames:
        best = 0.0
        for cls, conf, _cx, _cy, w, h in frame.get("b", ()):
            if conf <= best:
                continue
            if rule.classes is not None and cls not in rule.classes:
                continue
            if w * h < rule.min_area:
                continue
            best = conf
        peaks.append(best)
    return peaks


def frame_interval(header: dict) -> float:
    fps = header.get("fps") or 0.0
    return header.get("stride", 1) / fps if fps else 0.0


def duration_s(header: dict, frames: list[dict]) -> float:
    """Seconds of footage the scored frames cover — to the last scored frame's
    interval, capped at the clip, so a run stopped halfway is charged only the
    part it watched."""
    fps = header.get("fps") or 0.0
    if not frames or not fps:
        return 0.0
    end = frames[-1]["f"] + header.get("stride", 1)
    count = header.get("frame_count") or 0
    if count:
        end = min(end, count)
    return end / fps


def events(header: dict, frames: list[dict], peaks: list[float], rule: Rule,
           conf: float | None = None) -> list[dict]:
    """Alert events under ``rule`` (at ``conf`` when given, for sweeps)."""
    threshold = rule.conf if conf is None else conf
    interval = frame_interval(header)
    positive = [p >= threshold and p > 0 for p in peaks]

    out: list[dict] = []
    window = 0
    current = None
    for i, frame in enumerate(frames):
        window += positive[i]
        if i >= rule.n:
            window -= positive[i - rule.n]
        if window >= rule.k:
            if current is None:
                current = {"start": frame["t"], "start_f": frame["f"], "frames": 0,
                           "peak": 0.0, "peak_f": frame["f"], "peak_t": frame["t"]}
            current["end"] = round(frame["t"] + interval, 4)
            current["frames"] += 1
            if peaks[i] >= threshold and peaks[i] > current["peak"]:
                current["peak"] = peaks[i]
                current["peak_f"] = frame["f"]
                current["peak_t"] = frame["t"]
        elif current is not None:
            out.append(current)
            current = None
    if current is not None:
        out.append(current)

    merged: list[dict] = []
    for event in out:
        if merged and event["start"] - merged[-1]["end"] <= rule.gap:
            last = merged[-1]
            last["end"] = event["end"]
            last["frames"] += event["frames"]
            if event["peak"] > last["peak"]:
                last.update(peak=event["peak"], peak_f=event["peak_f"],
                            peak_t=event["peak_t"])
        else:
            merged.append(event)
    return merged


def event_classes(frames: list[dict], indices: list[int], event: dict, rule: Rule,
                  conf: float) -> list[str]:
    """The classes that put an event's frames over the threshold. ``indices``
    is ``[f["f"] for f in frames]``, for the bisect into the event's span."""
    seen = set()
    for frame in frames[bisect_left(indices, event["start_f"]):]:
        if frame["t"] >= event["end"]:
            break
        for cls, c, _cx, _cy, w, h in frame.get("b", ()):
            if (c >= conf and w * h >= rule.min_area
                    and (rule.classes is None or cls in rule.classes)):
                seen.add(cls)
    return sorted(seen)


def timeline(frames: list[dict], peaks: list[float]) -> list[list[float]]:
    """``[[t, peak], …]`` max-pooled to at most :data:`TIMELINE_POINTS`."""
    if len(frames) <= TIMELINE_POINTS:
        return [[f["t"], round(p, 4)] for f, p in zip(frames, peaks)]
    size = len(frames) / TIMELINE_POINTS
    out = []
    for b in range(TIMELINE_POINTS):
        lo, hi = int(b * size), int((b + 1) * size)
        j = max(range(lo, hi), key=lambda i: peaks[i])
        out.append([frames[j]["t"], round(peaks[j], 4)])
    return out


def sweep_points(floor: float, current: float) -> list[float]:
    points = {round(floor, 4), round(current, 4)}
    c = SWEEP_STEP
    while c < 1.0 - 1e-9:
        if c >= floor:
            points.add(round(c, 4))
        c += SWEEP_STEP
    return sorted(points)


# ------------------------------------------------------------------ labels
def visible_spans(track: dict, frames_count: int) -> list[tuple[int, int]]:
    """Inclusive ``(first, last)`` frame spans over which ``track`` is drawn —
    the same visibility :func:`video_labels.box_at` gives frame by frame, read
    off the keyframes rather than walked."""
    spans = []
    start = None
    for frame, enabled, *_box in track["keyframes"]:
        if enabled and start is None:
            start = frame
        elif not enabled:
            # Shown on its own frame either way (Label Studio's lifespan rule).
            spans.append((frame if start is None else start, frame))
            start = None
    if start is not None:
        last = frames_count - 1 if frames_count else track["keyframes"][-1][0]
        spans.append((start, last))
    if frames_count:
        spans = [(a, min(b, frames_count - 1)) for a, b in spans if a < frames_count]
    return spans


def incidents(labels: dict, fps: float, rule: Rule) -> list[dict]:
    """Time spans with at least one labelled object of the rule's classes on
    screen, gaps up to ``rule.gap`` closed."""
    count = labels.get("frames_count") or 0
    raw = []
    for track in labels["tracks"]:
        if rule.classes is not None and track["label"] not in rule.classes:
            continue
        for first, last in visible_spans(track, count):
            raw.append((first / fps, (last + 1) / fps, track["label"]))
    return merge_spans(raw, rule.gap)


def segment_incidents(segments, rule: Rule) -> list[dict]:
    """Incidents from hand-marked segments (``VideoSegment`` rows or dicts),
    filtered and merged exactly as tracked ones are."""
    raw = []
    for segment in segments:
        label = segment["label"] if isinstance(segment, dict) else segment.label
        start = segment["start"] if isinstance(segment, dict) else segment.start
        end = segment["end"] if isinstance(segment, dict) else segment.end
        if rule.classes is None or label in rule.classes:
            raw.append((float(start), float(end), label))
    return merge_spans(raw, rule.gap)


def merge_spans(raw: list[tuple[float, float, str]], gap: float) -> list[dict]:
    """``(start, end, class)`` spans as incidents, overlaps and gaps up to
    ``gap`` seconds joined."""
    raw = sorted(raw)
    out: list[dict] = []
    for start, end, label in raw:
        if out and start - out[-1]["end"] <= gap:
            out[-1]["end"] = max(out[-1]["end"], end)
            out[-1]["classes"].add(label)
        else:
            out.append({"start": start, "end": end, "classes": {label}})
    for incident in out:
        incident["start"] = round(incident["start"], 4)
        incident["end"] = round(incident["end"], 4)
        incident["classes"] = sorted(incident["classes"])
    return out


def _overlaps(event: dict, span: dict) -> bool:
    return event["start"] < span["end"] and event["end"] > span["start"]


def score_incidents(spans: list[dict], found: list[dict]) -> tuple[list[dict], int]:
    """Each incident with ``caught`` and ``latency``; and how many alert
    events overlapped no incident (false alarms)."""
    scored = []
    overlapping = set()
    for incident in spans:
        hits = [i for i, e in enumerate(found) if _overlaps(e, incident)]
        overlapping.update(hits)
        first = min((found[i]["start"] for i in hits), default=None)
        scored.append({**incident, "caught": bool(hits),
                       "latency": (round(max(0.0, first - incident["start"]), 3)
                                   if first is not None else None)})
    return scored, len(found) - len(overlapping)


def _xyxy(cx, cy, w, h):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def track_metrics(header: dict, frames: list[dict], labels: dict, rule: Rule) -> list[dict]:
    """Per labelled track of the rule's classes: how it was found frame by
    frame. Frames the model failed on are left out — there is no answer."""
    interval = frame_interval(header)
    scored = [f for f in frames if "error" not in f]
    boxes_at = video_labels.expand(labels, frames=[f["f"] for f in scored])
    hits: dict[str, list[tuple[float, bool]]] = {}
    for frame in scored:
        gts = [g for g in boxes_at.get(frame["f"], [])
               if rule.classes is None or g[1] in rule.classes]
        if not gts:
            continue
        claimed: set[int] = set()
        preds = sorted((b for b in frame.get("b", ())
                        if b[1] >= rule.conf and b[4] * b[5] >= rule.min_area),
                       key=lambda b: -b[1])
        for cls, _conf, cx, cy, w, h in preds:
            box = _xyxy(cx, cy, w, h)
            best, best_iou = None, rule.iou
            for i, (_tid, label, gx, gy, gw, gh) in enumerate(gts):
                if i in claimed or label != cls:
                    continue
                iou = _iou(box, _xyxy(gx, gy, gw, gh))
                if iou >= best_iou:
                    best, best_iou = i, iou
            if best is not None:
                claimed.add(best)
        for i, (track_id, *_rest) in enumerate(gts):
            hits.setdefault(track_id, []).append((frame["t"], i in claimed))

    out = []
    for number, track in enumerate(labels["tracks"], start=1):
        seen = hits.get(track["id"])
        if not seen:
            continue
        found = [ok for _t, ok in seen]
        first_found = next((t for t, ok in seen if ok), None)
        runs = sum(1 for i, ok in enumerate(found) if ok and (i == 0 or not found[i - 1]))
        longest = gap = 0
        started = False
        for ok in found:
            if ok:
                started, gap = True, 0
            elif started:
                gap += 1
                longest = max(longest, gap)
        out.append({
            "track": track["id"], "number": number, "label": track["label"],
            "first_seen": seen[0][0],
            "frames": len(seen),
            "visible_s": round(len(seen) * interval, 3),
            "recall": round(sum(found) / len(found), 4),
            "first_found": first_found,
            "time_to_detect": (round(first_found - seen[0][0], 3)
                               if first_found is not None else None),
            "dropouts": max(0, runs - 1),
            "longest_miss_s": round(longest * interval, 3),
        })
    return out


def _median(values: list[float]) -> float | None:
    values = sorted(values)
    if not values:
        return None
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def _segment_truth(run, gt: str | None) -> tuple[bool, dict[int, list]]:
    """``(use_segments, {video id: [segment dict, …]})``. With hand-marked
    segments as the truth, every clip marked complete has an entry — empty when
    nothing happens in it; otherwise the dict is empty."""
    from videos.services import video_segments

    use_segments = gt == video_segments.SEGMENTS_GT
    segments_by_video: dict[int, list] = {}
    if use_segments:
        from videos.models import VideoSegment

        marked = video_segments.run_marked_video_ids(run)
        for segment in VideoSegment.objects.filter(video_id__in=marked):
            label = video_labels.map_label(segment.label, run.class_map)
            if label:
                segments_by_video.setdefault(segment.video_id, []).append(
                    {"label": label, "start": segment.start, "end": segment.end})
        for video_id in marked:
            segments_by_video.setdefault(video_id, [])
    return use_segments, segments_by_video


# ------------------------------------------------------------------ compare
#: What the rule comparison draws when the page names nothing.
DEFAULT_VARIANTS = "1/1, 2/3, 3/5, 5/10"
MAX_VARIANTS = 8


def parse_variants(raw: str, base: Rule) -> tuple[list[Rule] | None, str | None]:
    """Rules to compare, from ``"k/n, k/n@gap, …"``: each one ``base`` with its
    k, n and (when given) merge gap replaced. ``base`` itself is always among
    them, first, so the rule on screen is on the chart."""
    from dataclasses import replace

    out = [base]
    for token in (raw or "").replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        kn, _, gap_text = token.partition("@")
        k_text, slash, n_text = kn.partition("/")
        try:
            k, n = int(k_text), int(n_text) if slash else None
            gap = float(gap_text.rstrip("s ")) if gap_text else base.gap
        except ValueError:
            return None, f"Cannot read {token!r} — write k/n, or k/n@gap seconds."
        if n is None or not 1 <= k <= n <= 1000 or not 0 <= gap <= 3600:
            return None, f"{token!r}: need 1 ≤ k ≤ n ≤ 1000 and a gap of 0–3600 s."
        rule = replace(base, k=k, n=n, gap=gap)
        if rule not in out:
            out.append(rule)
    if len(out) > MAX_VARIANTS:
        return None, f"At most {MAX_VARIANTS} rules at once."
    return out, None


# ------------------------------------------------------------- fast scoring
# What follows scores alerts over a whole run at once, on the columns of
# :mod:`videos.services.video_arrays` rather than frame by frame. It computes
# exactly what :func:`events` and :func:`score_incidents` compute — the same
# events, rounded the same way, the same incidents and the same all-or-nothing
# false alarm call — but from the *positive* frames only: a frame fires when k
# of the last n scored frames are positive, so every firing stretch lies within
# n − 1 frames after a positive one, and the frames in between never need
# touching. That is what makes a confidence sweep, or every k of n at every
# confidence, cheap on a test set of millions of frames.

#: Clip ``c``'s times are keyed ``c × _CLIP_KEY + t`` for the searches that
#: pair alerts with incidents across all clips at once. Exact: every time is a
#: 4-decimal number below a day, far above the key's float resolution, so order
#: and equality survive the offset; differences are always taken on the times
#: themselves.
_CLIP_KEY = 1e6


def _arrays(run):
    from videos.services import video_arrays

    return video_arrays.run_arrays(run, clip_files(run), _score_stride.get())


def _positives(peaks, conf: float, frames_in):
    """Global indices of positive frames among ``frames_in`` (a bool mask)."""
    return np.flatnonzero((peaks >= conf) & (peaks > 0) & frames_in)


class _FrameEvidence:
    """k of n over frames: a frame is positive when its eligible peak clears
    the confidence."""

    box_ok = None

    def __init__(self, A, rule: Rule):
        self.peaks = A.peaks(rule.classes, rule.min_area)

    def at(self, conf: float, frames_in):
        """``(P, key)``: positive frames, and ``None`` -- the clip is the key."""
        return _positives(self.peaks, conf, frames_in), None


class _TrackEvidence:
    """k of n per tracked object: the *hits* are boxes the tracker associated
    with a target, passing the class and size filters; ``at`` gives those at a
    confidence as frames sorted by (target, frame), each target its own key."""

    def __init__(self, A, rule: Rule):
        tracks = A.tracks()
        ok = tracks >= 0
        if rule.classes is not None:
            wanted = [i for i, name in enumerate(A.names) if name in rule.classes]
            ok &= np.isin(A.cls, np.asarray(wanted, dtype=np.int16))
        if rule.min_area > 0:
            ok &= A.area() >= rule.min_area
        boxes = np.flatnonzero(ok)
        frame = np.searchsorted(A.off, boxes, side="right") - 1
        key = tracks[boxes]
        order = np.lexsort((frame, key))
        self.frame, self.key = frame[order], key[order]
        self.conf = A.conf[boxes][order]
        self.box_ok = ok
        # Per frame, the best tracked hit: what the strip and event peaks show.
        self.peaks = np.zeros(len(A.f))
        if len(boxes):
            np.maximum.at(self.peaks, frame, A.conf[boxes])

    def at(self, conf: float, frames_in):
        keep = (self.conf >= conf) & frames_in[self.frame]
        return self.frame[keep], self.key[keep]


def _evidence(A, rule: Rule):
    return _TrackEvidence(A, rule) if rule.per_track else _FrameEvidence(A, rule)


def _merge_runs(A, lo, hi):
    """Firing stretches of many targets as maximal stretches: sorted by start,
    joined where they overlap or touch within a clip."""
    empty = np.empty(0, dtype=np.int64)
    if not len(lo):
        return empty, empty
    order = np.argsort(lo, kind="stable")
    lo, hi = lo[order], hi[order]
    cp = A.clip[lo]
    reach = np.maximum.accumulate(hi)
    new = np.ones(len(lo), dtype=bool)
    new[1:] = (lo[1:] > reach[:-1] + 1) | (cp[1:] != cp[:-1])
    starts = np.flatnonzero(new)
    stops = np.append(starts[1:] - 1, len(lo) - 1)
    return lo[starts], reach[stops]


def _firing_runs(A, P, k: int, n: int, key=None):
    """``(lo, hi)``: maximal stretches of firing frames, as global frame
    indices, from the sorted positive frames ``P``. Frame i fires when some k
    consecutive positives of its clip, the last at or before i, all lie in
    (i − n, i] — i.e. i ∈ [P[j], P[j−k+1] + n − 1] for some j.

    With ``key`` (one per positive, ``P`` sorted by key then frame), the k must
    share a key -- one tracked object -- and every key's stretches are merged."""
    empty = np.empty(0, dtype=np.int64)
    if len(P) < k:
        return empty, empty
    same = A.clip if key is None else None
    if k == 1:
        lo, anchor = P, P
    else:
        lo, anchor = P[k - 1:], P[:len(P) - k + 1]
        if key is None:
            match = same[anchor] == same[lo]
        else:
            match = key[:len(P) - k + 1] == key[k - 1:]
        ok = match & (lo - anchor <= n - 1)
        lo, anchor = lo[ok], anchor[ok]
        if not len(lo):
            return empty, empty
    cp = A.clip[lo]
    hi = np.minimum(anchor + (n - 1), A.last[cp])
    if key is not None:
        return _merge_runs(A, lo, hi)
    # Both ends rise with j within a clip, so overlapping or touching
    # stretches are runs of consecutive entries.
    new = np.ones(len(lo), dtype=bool)
    new[1:] = (lo[1:] > hi[:-1] + 1) | (cp[1:] != cp[:-1])
    starts = np.flatnonzero(new)
    stops = np.append(starts[1:] - 1, len(lo) - 1)
    return lo[starts], hi[stops]


class _Events:
    """Alert events (merged), as arrays: ``lo`` / ``hi`` global frame index of
    the first and last firing frame, ``start`` / ``end`` seconds (as
    :func:`events` gives them), ``clip`` position, and ``raw_lo`` / ``raw_hi``
    / ``group`` for the unmerged firing runs."""

    def __init__(self, A, lo, hi, gap: float):
        ends = A.ends()
        cp = A.clip[lo]
        start, end = A.t[lo], ends[hi]
        new = np.ones(len(lo), dtype=bool)
        new[1:] = (cp[1:] != cp[:-1]) | (start[1:] - end[:-1] > gap)
        g = np.flatnonzero(new)
        gl = np.append(g[1:] - 1, len(lo) - 1) if len(g) else g
        self.raw_lo, self.raw_hi = lo, hi
        self.group = np.cumsum(new) - 1
        self.lo, self.hi = lo[g], hi[gl]
        self.start, self.end = start[g], end[gl]
        self.clip = cp[g]

    def __len__(self):
        return len(self.lo)


def _events_at(A, src, conf: float, k: int, n: int, gap: float, frames_in) -> _Events:
    P, key = src.at(conf, frames_in)
    lo, hi = _firing_runs(A, P, k, n, key)
    return _Events(A, lo, hi, gap)


class _Incidents:
    """Incidents of many clips: ``clip`` position, ``start`` / ``end`` seconds,
    sorted by clip then time (each clip's are disjoint: :func:`merge_spans`)."""

    def __init__(self, by_clip: dict[int, list[dict]]):
        clip, start, end = [], [], []
        for c in sorted(by_clip):
            for span in by_clip[c]:
                clip.append(c)
                start.append(span["start"])
                end.append(span["end"])
        self.clip = np.asarray(clip, dtype=np.int64)
        self.start = np.asarray(start, dtype=np.float64)
        self.end = np.asarray(end, dtype=np.float64)
        self.key = self.clip * _CLIP_KEY + self.start

    def __len__(self):
        return len(self.start)


def _score(ev: _Events, inc: _Incidents):
    """:func:`score_incidents` for all clips at once: per event whether it
    overlaps an incident; per incident whether it was caught, and the
    unrounded time to detect (valid where caught)."""
    E = len(ev)
    if not len(inc):
        return np.zeros(E, dtype=bool), np.zeros(0, dtype=bool), np.zeros(0)
    hit = np.zeros(E, dtype=bool)
    if E:
        ev_clip = ev.clip.astype(np.int64)
        # The last incident starting before the event ends is the one ending
        # last among those, so it alone decides whether any overlaps.
        j = np.searchsorted(inc.key, ev_clip * _CLIP_KEY + ev.end, side="left") - 1
        jj = np.maximum(j, 0)
        hit = (j >= 0) & (inc.clip[jj] == ev_clip) & (inc.end[jj] > ev.start)
        # The first event ending after the incident starts is the earliest
        # that can overlap it.
        m = np.searchsorted(ev_clip * _CLIP_KEY + ev.end, inc.key, side="right")
        mm = np.minimum(m, E - 1)
        caught = (m < E) & (ev_clip[mm] == inc.clip) & (ev.start[mm] < inc.end)
        latency = np.maximum(0.0, ev.start[mm] - inc.start)
    else:
        caught = np.zeros(len(inc), dtype=bool)
        latency = np.zeros(len(inc))
    return hit, caught, latency


def _median_rounded(values: np.ndarray, digits: int = 3) -> float | None:
    """:func:`_median` of ``[round(v, digits) for v in values]``, rounding only
    the middle values (rounding keeps order)."""
    if not len(values):
        return None
    values = np.sort(values)
    mid = len(values) // 2
    if len(values) % 2:
        return round(float(values[mid]), digits)
    return (round(float(values[mid - 1]), digits) + round(float(values[mid]), digits)) / 2


def _seconds(A, c: int) -> float:
    """:func:`duration_s` of clip ``c``."""
    header = A.headers[c]
    fps = header.get("fps") or 0.0
    if not A.sizes[c] or not fps:
        return 0.0
    end = int(A.f[A.last[c]]) + header.get("stride", 1)
    count = header.get("frame_count") or 0
    if count:
        end = min(end, count)
    return end / fps


def _truth(run, A, gt: str | None, rule: Rule, chosen, *, need_fps: bool = True):
    """Which clips alerts can be judged on, and their incidents under ``rule``:
    ``(judged {position: spans}, negative set, labels {position: labels})``.
    A negative clip is judged with no incidents; with ``gt``, so is every clip
    it labels. Incidents after the point a stopped run quit are dropped."""
    use_segments, segments_by_video = _segment_truth(run, gt)
    judged: dict[int, list[dict]] = {}
    negative: set[int] = set()
    labels_at: dict[int, dict] = {}
    for c, video_id in enumerate(A.video_ids):
        if c not in chosen:
            continue
        fps = A.headers[c].get("fps")
        is_negative = bool(run.results.get(str(video_id), {}).get("negative"))
        if is_negative:
            negative.add(c)
            if fps or not need_fps:
                judged[c] = []
            continue
        if not gt or not fps:
            continue
        if use_segments:
            if video_id not in segments_by_video:
                continue
            spans = segment_incidents(segments_by_video[video_id], rule)
        else:
            labels = video_labels.load_run_labels(run, gt, video_id)
            if labels is None:
                continue
            labels_at[c] = labels
            spans = incidents(labels, fps, rule)
        seconds = _seconds(A, c)
        judged[c] = [i for i in spans if i["start"] < seconds]
    return judged, negative, labels_at, use_segments


def _chosen(A, video_ids) -> set[int]:
    return {c for c, vid in enumerate(A.video_ids)
            if video_ids is None or vid in video_ids}


def _frames_in(A, clips) -> np.ndarray:
    mask = np.zeros(len(A.sizes), dtype=bool)
    if clips:
        mask[list(clips)] = True
    return mask[A.clip] if len(A.clip) else np.zeros(0, dtype=bool)


def _busy(spans: list[dict], seconds: float) -> float:
    return sum(min(i["end"], seconds) - min(i["start"], seconds) for i in spans)


# ------------------------------------------------------------------ compare
def compare_rules(run, variants: list[Rule], gt: str | None = None,
                  video_ids=None, dedupe: bool = True) -> dict:
    """The confidence sweep under several k-of-n / gap variants of one rule
    (``variants[0]`` is the one on screen; class and size filters are its).

    Per variant and confidence: false-alarm **events** and the **time** spent
    in them, both over all quiet footage — negative clips, plus the empty
    stretches of clips with ground truth when ``gt`` is given — and with ground
    truth, the share of incidents caught. Time counts whole false events only:
    an alert that overlaps an incident is a catch, its overhang past the
    incident included, so zero false events is always zero false time. Events
    and time can still disagree: a longer window fires more but merges nearby
    alerts into fewer, longer events, and stretches some into a real incident,
    where they stop counting as false. Clips with neither a negative mark nor ground truth
    have nothing to judge alerts against and are left out.

    ``video_ids`` narrows it to those clips, as :func:`report`'s does."""
    if single_frame(run):
        # Every k of n is 1 of 1 here; only a different gap is a different
        # rule. ``dedupe=False`` keeps one entry per variant asked (the
        # head-to-head pairs A's and B's variants by position).
        fitted = []
        for v in variants:
            v = fit_rule(run, v)
            if not dedupe or v not in fitted:
                fitted.append(v)
        variants = fitted
    base = variants[0]
    confs = sweep_points(run.prediction_floor, base.conf)
    A = _arrays(run)
    chosen = _chosen(A, video_ids)
    src = _evidence(A, base)

    out = []
    scored_clips = 0
    fps_seen = None
    for v, rule in enumerate(variants):
        judged, _negative, _labels, _seg = _truth(run, A, gt, rule, chosen)
        if v == 0:
            scored_clips = len(judged)
            fps_seen = next((A.headers[c]["fps"] for c in sorted(judged)), None)
        quiet_s = 0.0
        for c, spans in judged.items():
            seconds = _seconds(A, c)
            quiet_s += max(0.0, seconds - _busy(spans, seconds))
        inc = _Incidents(judged)
        frames_in = _frames_in(A, judged)
        points = []
        hours_quiet = quiet_s / 3600.0
        for c in confs:
            ev = _events_at(A, src, c, rule.k, rule.n, rule.gap, frames_in)
            hit, caught, latency = _score(ev, inc)
            false_n = int((~hit).sum())
            false_s = float((ev.end - ev.start)[~hit].sum())
            caught_n = int(caught.sum())
            points.append({
                "conf": c,
                "false_alarms": false_n,
                "per_hour": round(false_n / hours_quiet, 2) if hours_quiet else None,
                "false_alert_s": round(false_s, 2),
                "alert_share": round(false_s / quiet_s, 5) if quiet_s else None,
                "event_recall": round(caught_n / len(inc), 4) if len(inc) else None,
                "median_latency": _median_rounded(latency[caught])})
        out.append({
            "k": rule.k, "n": rule.n, "gap": rule.gap, "current": v == 0,
            "window_s": None, "incidents": len(inc),
            "quiet_hours": round(hours_quiet, 7), "points": points,
        })
    stride = run.frame_stride
    for entry, rule in zip(out, variants):
        entry["window_s"] = rule.window_s(stride, fps_seen) if fps_seen else None
    return {"clips": scored_clips, "has_truth": bool(gt), "per_track": base.per_track,
            "variants": out}


# ------------------------------------------------------------------- search
#: How far the k-of-n search goes by default, and at most.
SEARCH_MAX_N = 20
SEARCH_MAX_N_LIMIT = 30
#: The default false alarm rate cap and catch rate floor of the search's goals.
SEARCH_MAX_PER_HOUR = 1.0
SEARCH_MIN_RECALL = 0.9
#: The fastest goal's settings catch at least this share of what the best
#: silent setting catches.
SEARCH_FASTEST_SHARE = 0.9
#: Alert-precision goals: most caught with at most this share of alerts false.
SEARCH_FALSE_SHARES = (0.05, 0.10)


def _pairs(A, P, cP, k: int, tracked: bool = False):
    """Every same-clip run of ``k`` consecutive positives of ``P`` (their clips
    ``cP``) as ``(lo, anchor, span, clip, clip_last)``: the last and first
    positive of the run, ``lo - anchor``, and its clip's last frame -- what
    :func:`_firing_runs` pairs for each ``n``, done once for every ``n``, with
    streaks collapsed (``anchor`` is then the streak's last first positive)."""
    if len(P) < k:
        return None
    if k == 1:
        lo, anchor, cp = P, P, cP
    else:
        same = cP[k - 1:] == cP[:len(P) - k + 1]
        lo, anchor = P[k - 1:][same], P[:len(P) - k + 1][same]
        cp = cP[k - 1:][same]
    if not len(lo):
        return None
    # Collapse streaks: consecutive pairs whose both ends step by one frame in
    # one clip share one span, so for any n they are all kept or all dropped,
    # and when kept their stretches touch and merge into
    # [first lo, last anchor + n - 1]. Dense positives make these long, so each
    # n then works on far fewer entries -- with the same events out.
    brk = np.ones(len(lo), dtype=bool)
    brk[1:] = (np.diff(lo) != 1) | (np.diff(anchor) != 1) | (cp[1:] != cp[:-1])
    starts = np.flatnonzero(brk)
    stops = np.append(starts[1:] - 1, len(lo) - 1)
    span = lo[starts] - anchor[starts]
    lo, anchor, cp = lo[starts], anchor[stops], cp[starts]
    if tracked:
        # ``cp`` was the target; from here on it is the clip, entries by start.
        order = np.argsort(lo, kind="stable")
        lo, anchor, span = lo[order], anchor[order], span[order]
        cp = A.clip[lo]
    return lo, anchor, span, cp, A.last[cp]


def _runs_for_n(pairs, n: int, tracked: bool = False):
    """:func:`_firing_runs` for one ``n`` from :func:`_pairs`. ``tracked``:
    entries of many targets overlap, so stretches join on the running reach."""
    empty = np.empty(0, dtype=np.int64)
    if pairs is None:
        return empty, empty
    lo, anchor, span, cp, last = pairs
    ok = span <= n - 1
    if not ok.all():
        lo, anchor, cp, last = lo[ok], anchor[ok], cp[ok], last[ok]
    if not len(lo):
        return empty, empty
    hi = np.minimum(anchor + (n - 1), last)
    if tracked:
        hi = np.maximum.accumulate(hi)
    new = np.ones(len(lo), dtype=bool)
    new[1:] = (lo[1:] > hi[:-1] + 1) | (cp[1:] != cp[:-1])
    starts = np.flatnonzero(new)
    stops = np.append(starts[1:] - 1, len(lo) - 1)
    return lo[starts], hi[stops]


#: Threads the rule search spreads its confidences over (numpy releases the
#: GIL on the big array work, so they run side by side).
SEARCH_THREADS = 4


def _search_rows(A, src, confs, frames_in, inc, max_n: int, gap: float, groups=None, n_groups: int = 0):
    """Every ``k of n`` at every confidence, scored:
    ``(conf, k, n, false alarms, caught, median latency, false seconds,
    alerts)`` in (conf, n, k) order. With ``groups`` (a bucket index per
    incident, ``-1`` for none), each row also carries ``(caught, median
    latency)`` per bucket -- the same alerts judged on that bucket's incidents."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    A.ends()  # built once here, not raced for by the threads
    total = len(inc)
    masks = None
    if groups is not None:
        masks = [groups == g for g in range(n_groups)]

    def at_conf(c):
        P, key = src.at(c, frames_in)
        tracked = key is not None
        cP = key if tracked else A.clip[P]
        out = []
        for k in range(1, max_n + 1):
            pairs = _pairs(A, P, cP, k, tracked)
            for n in range(k, max_n + 1):
                lo, hi = _runs_for_n(pairs, n, tracked)
                ev = _Events(A, lo, hi, gap)
                hit, caught, latency = _score(ev, inc)
                false_n = int((~hit).sum())
                false_s = float((ev.end - ev.start)[~hit].sum())
                if total:
                    caught_n = int(caught.sum())
                    median = _median_rounded(latency[caught])
                else:
                    caught_n, median = 0, None
                row = (c, k, n, false_n, caught_n, median, false_s, len(ev))
                if masks is not None:
                    row = row + (tuple((int((caught & m).sum()), _median_rounded(latency[caught & m]))
                                       for m in masks),)
                out.append(row)
        return out

    with ThreadPoolExecutor(max_workers=max(1, min(SEARCH_THREADS, len(confs)))) as pool:
        rows = [r for part in pool.map(at_conf, confs) for r in part]
    rows.sort(key=lambda r: (r[0], r[2], r[1]))
    return rows


def search_rules(run, base: Rule, gt: str | None = None, video_ids=None,
                 max_n: int = SEARCH_MAX_N, top: int = 5,
                 max_per_hour: float = SEARCH_MAX_PER_HOUR,
                 min_recall: float = SEARCH_MIN_RECALL, incident_groups=None,
                 grid: bool = False) -> dict:
    """Every ``k of n`` (``1 ≤ k ≤ n ≤ max_n``) at every sweep confidence,
    with ``base``'s merge gap, class and size filters, scored over the clips
    :func:`compare_rules` scores — the same events, the same incidents and the
    same all-or-nothing false alarm call, so a setting found here lands on the
    chart with the numbers it was found with.

    Returns the best settings with **no** false alarm: most incidents caught,
    then fastest median detection, then the lower confidence, then the shorter
    window (without ground truth: the lowest confidence, then the shorter
    window). When no setting is silent, ``fewest`` holds the ones with the
    fewest false alarms instead.

    ``goals`` holds the best settings for each thing the page measures, each a
    list best first: ``silent`` (no false alarm, most caught — ``best`` again,
    or ``fewest`` when nothing is silent), ``under_rate`` (most caught at no
    more than ``max_per_hour`` false alarms an hour), ``least_noise`` (least
    false alerting time while catching at least ``min_recall`` of the
    incidents) and ``fastest`` (fastest median detection with no false alarm,
    among the settings catching at least :data:`SEARCH_FASTEST_SHARE` of what
    the best silent one catches). Those needing incidents are empty without
    ground truth.

    ``incident_groups(A, judged, labels_at, use_segments)`` -> ``(bucket index
    per incident in :class:`_Incidents` order, -1 for none; bucket count)`` adds
    ``by_group``: the same search answered per bucket, each judged on that
    bucket's incidents only while the false alarms stay the whole run's.

    ``grid`` adds every scored setting, so one chosen ``k of n`` can be read
    at each confidence later without searching again: ``{confs, max_n, gap,
    quiet_hours, incidents, rows}`` with ``rows`` as ``[conf, k, n, false
    alarms, caught, median latency, false seconds, alerts]``."""
    max_n = 1 if single_frame(run) else max(1, min(int(max_n), SEARCH_MAX_N_LIMIT))
    base = fit_rule(run, base)
    confs = sweep_points(run.prediction_floor, base.conf)
    A = _arrays(run)
    judged, _negative, labels_at, use_segments = _truth(run, A, gt, base, _chosen(A, video_ids))
    fps_seen = next((A.headers[c]["fps"] for c in sorted(judged)), None)
    quiet_s = 0.0
    for c, spans in judged.items():
        seconds = _seconds(A, c)
        quiet_s += max(0.0, seconds - _busy(spans, seconds))
    inc = _Incidents(judged)
    groups, n_groups = None, 0
    if incident_groups is not None:
        groups, n_groups = incident_groups(A, judged, labels_at, use_segments)
        groups = np.asarray(groups, dtype=np.int64)
    rows = _search_rows(A, _evidence(A, base), confs, _frames_in(A, judged),
                        inc, max_n, base.gap, groups, n_groups)
    ctx = dict(confs=confs, clips=len(judged), has_truth=bool(gt), max_n=max_n,
               single=single_frame(run), quiet_s=quiet_s, gap=base.gap, stride=run.frame_stride,
               fps_seen=fps_seen, top=top, max_per_hour=max_per_hour, min_recall=min_recall)
    out = _summarize(rows, incidents_total=len(inc), **ctx)
    out["per_track"] = base.per_track
    if grid:
        out["grid"] = {"confs": confs, "max_n": max_n, "gap": base.gap,
                       "quiet_hours": out["quiet_hours"], "incidents": len(inc),
                       "rows": [list(r[:8]) for r in rows]}
    if groups is not None:
        out["by_group"] = [
            _summarize([r[:4] + r[8][g] + r[6:8] for r in rows],
                       incidents_total=int((groups == g).sum()), **ctx)
            for g in range(n_groups)]
    return out


def _summarize(rows, *, confs, clips, has_truth, max_n, single, quiet_s, gap, stride, fps_seen,
               top, max_per_hour, min_recall, incidents_total) -> dict:
    """:func:`search_rules`'s answer from its scored rows."""
    hours = quiet_s / 3600.0

    def out(row):
        c, k, n, false_n, caught_n, median, false_s, alerts_n = row[:8]
        return {"conf": c, "k": k, "n": n, "gap": gap,
                "window_s": round(n * stride / fps_seen, 3) if fps_seen else None,
                "false_alarms": false_n,
                "per_hour": round(false_n / hours, 2) if hours else None,
                "false_alert_s": round(false_s, 2),
                "alert_share": round(false_s / quiet_s, 5) if quiet_s else None,
                "caught": caught_n,
                "alerts": alerts_n,
                "alert_precision": round((alerts_n - false_n) / alerts_n, 4) if alerts_n else None,
                "event_recall": round(caught_n / incidents_total, 4) if incidents_total else None,
                "median_latency": median}

    inf = float("inf")

    def by_catch(row):
        c, k, n, false_n, caught_n, median = row[:6]
        if has_truth:
            return (-caught_n, median if median is not None else inf, c, n, k)
        return (c, n, k)

    silent = sorted((r for r in rows if r[3] == 0), key=by_catch)
    fewest = [] if silent else sorted(rows, key=lambda r: (r[3], *by_catch(r)))
    goals = {"silent": silent or fewest}
    judged_truth = has_truth and incidents_total > 0
    if judged_truth and hours:
        cap = max_per_hour * hours
        goals["under_rate"] = sorted((r for r in rows if r[3] <= cap + 1e-9),
                                     key=lambda r: (*by_catch(r)[:2], r[3], *by_catch(r)[2:]))
        need = min_recall * incidents_total
        goals["least_noise"] = sorted(
            (r for r in rows if r[4] >= need - 1e-9),
            key=lambda r: (r[6], r[3], *by_catch(r)))
        # Among silent settings that catch nearly as much as the best one: a
        # rule that barely fires is fast on the few it catches.
        near = SEARCH_FASTEST_SHARE * max((r[4] for r in silent), default=0)
        goals["fastest"] = sorted((r for r in silent if r[5] is not None and r[4] >= near - 1e-9),
                                  key=lambda r: (r[5], -r[4], r[0], r[2], r[1]))
    else:
        goals.update(under_rate=[], least_noise=[], fastest=[])
    # Most caught while at most a share of the alerts raised are false (alert
    # precision ≥ 1 - share): the alert-level twin of the frame curve's
    # recall @ precision. A rule that raises nothing is no answer.
    for share in SEARCH_FALSE_SHARES:
        goals[f"false_share_{int(round(share * 100))}"] = sorted(
            (r for r in rows if r[7] and r[3] <= share * r[7] + 1e-9),
            key=lambda r: (*by_catch(r)[:2], r[3], *by_catch(r)[2:])) if judged_truth else []
    # The best k of n at each confidence on its own, so the confidence and the
    # window can be chosen together: the silent best (or, when nothing at that
    # confidence is silent, the fewest false alarms) and the best under the cap.
    by_conf = []
    for c in confs:
        at = [r for r in rows if r[0] == c]
        quiet = sorted((r for r in at if r[3] == 0), key=by_catch)
        entry = {"conf": c,
                 "silent": out(quiet[0]) if quiet else None,
                 "fewest": None if quiet else (out(min(at, key=lambda r: (r[3], *by_catch(r)))) if at else None),
                 "under_rate": None}
        if judged_truth and hours:
            capped = [r for r in at if r[3] <= max_per_hour * hours + 1e-9]
            if capped:
                entry["under_rate"] = out(min(capped, key=lambda r: (*by_catch(r)[:2], r[3], *by_catch(r)[2:])))
        by_conf.append(entry)
    return {"clips": clips, "has_truth": has_truth, "max_n": max_n,
            "single_frame": single,
            "rules_tried": max_n * (max_n + 1) // 2, "confidences": len(confs),
            "quiet_hours": round(hours, 7), "incidents": incidents_total,
            "max_per_hour": max_per_hour, "min_recall": min_recall,
            "best_recall": (round(max(r[4] for r in rows) / incidents_total, 4)
                            if rows and incidents_total else None),
            "silent_found": bool(silent),
            "best": [out(r) for r in silent[:top]],
            "fewest": [out(r) for r in fewest[:top]],
            "goals": {name: [out(r) for r in found[:top]] for name, found in goals.items()},
            "by_conf": by_conf}


# -------------------------------------------------------------------- report
def _clip_timeline(A, c: int, peaks) -> list[list[float]]:
    """:func:`timeline` of clip ``c``, vectorized."""
    lo, size = int(A.first[c]), int(A.sizes[c])
    t, p = A.t[lo:lo + size], peaks[lo:lo + size]
    if size <= TIMELINE_POINTS:
        return [[float(a), round(float(b), 4)] for a, b in zip(t, p)]
    bounds = (np.arange(TIMELINE_POINTS + 1) * (size / TIMELINE_POINTS)).astype(np.int64)
    p = p[:bounds[-1]]  # bin b is range(int(b·size), int((b+1)·size)), as timeline() cuts it
    best = np.maximum.reduceat(p, bounds[:-1])
    # The first frame of each bin holding its maximum, as max() picks it.
    bin_of = np.repeat(np.arange(TIMELINE_POINTS), np.diff(bounds))
    at_max = np.flatnonzero(p == best[bin_of])
    first = at_max[np.unique(bin_of[at_max], return_index=True)[1]]
    return [[float(t[j]), round(float(p[j]), 4)] for j in first]


def clip_timeline(run, video_id: int, rule: Rule) -> dict:
    """One clip's ``timeline`` and ``error_times`` under ``rule`` — what the
    report leaves out when asked for without timelines."""
    rule = fit_rule(run, rule)
    A = _arrays(run)
    c = A.video_ids.index(video_id)
    lo, hi = int(A.first[c]), int(A.last[c]) + 1
    return {"video_id": video_id,
            "timeline": _clip_timeline(A, c, _evidence(A, rule).peaks),
            "error_times": A.t[lo:hi][A.err[lo:hi]].tolist()}


def _event_dicts(A, ev: _Events, peaks, rule: Rule, box_ok=None) -> list[dict]:
    """The merged events as :func:`events` and :func:`event_classes` give
    them, ``classes`` included."""
    if not len(ev):
        return []
    F = len(A.f)
    mark = np.zeros(F + 1, dtype=np.int32)
    np.add.at(mark, ev.raw_lo, 1)
    np.add.at(mark, ev.raw_hi + 1, -1)
    firing = np.cumsum(mark[:-1]) > 0
    counted = np.concatenate(([0], np.cumsum(firing)))
    value = np.where(firing & (peaks >= rule.conf), peaks, 0.0)
    wanted = None
    if rule.classes is not None:
        wanted = np.asarray([i for i, name in enumerate(A.names) if name in rule.classes],
                            dtype=np.int16)
    area = A.area() if rule.min_area > 0 else None
    out = []
    for i in range(len(ev)):
        lo, hi = int(ev.lo[i]), int(ev.hi[i])
        c = int(ev.clip[i])
        j = lo + int(np.argmax(value[lo:hi + 1]))
        end = float(ev.end[i])
        # Boxes on every frame from the first firing one up to the event's end.
        stop = lo + int(np.searchsorted(A.t[lo:int(A.last[c]) + 1], end, side="left"))
        b0, b1 = int(A.off[lo]), int(A.off[stop])
        keep = A.conf[b0:b1] >= rule.conf
        if box_ok is not None:
            keep &= box_ok[b0:b1]
        if wanted is not None:
            keep &= np.isin(A.cls[b0:b1], wanted)
        if area is not None:
            keep &= area[b0:b1] >= rule.min_area
        out.append({
            "start": float(ev.start[i]), "start_f": int(A.f[lo]),
            "frames": int(counted[hi + 1] - counted[lo]),
            "peak": round(float(value[j]), 4), "peak_f": int(A.f[j]), "peak_t": float(A.t[j]),
            "end": end,
            "classes": sorted(A.names[x] for x in np.unique(A.cls[b0:b1][keep]).tolist()),
        })
    return out


def _track_frames(A, c: int, rule: Rule) -> list[dict]:
    """Clip ``c``'s frames as :func:`track_metrics` reads them, with only the
    boxes at the rule's confidence (it drops the rest anyway)."""
    lo, size = int(A.first[c]), int(A.sizes[c])
    geom = A.geometry(c)
    base = int(A.off[lo])
    frames = []
    for i in range(lo, lo + size):
        if A.err[i]:
            frames.append({"f": int(A.f[i]), "t": float(A.t[i]), "error": True})
            continue
        b0, b1 = int(A.off[i]), int(A.off[i + 1])
        keep = np.flatnonzero(A.conf[b0:b1] >= rule.conf)
        frames.append({"f": int(A.f[i]), "t": float(A.t[i]), "b": [
            [A.names[A.cls[b0 + x]], float(A.conf[b0 + x]), *geom[b0 - base + x].tolist()]
            for x in keep.tolist()]})
    return frames


def report(run, rule: Rule, gt: str | None = None, video_ids=None,
           timelines: bool = True) -> dict:
    """Everything the analytics page draws, for one rule.

    ``gt`` is an annotator whose synced tracks are the ground truth, or
    :data:`video_segments.SEGMENTS_GT` for the hand-marked incidents of every
    clip marked complete — which say when, not where, so they score incidents
    and leave the track table empty.

    ``video_ids`` narrows the report to those clips — how the head-to-head
    page scores two runs over exactly the clips both of them finished.

    ``timelines=False`` leaves each clip's ``timeline`` and ``error_times``
    out (``None``): on a big test set they are most of the response, and the
    page asks :func:`clip_timeline` for the one clip it opens."""
    rule = fit_rule(run, rule)
    A = _arrays(run)
    chosen = _chosen(A, video_ids)
    src = _evidence(A, rule)
    peaks = src.peaks
    judged, negative_set, labels_at, use_segments = _truth(run, A, gt, rule, chosen,
                                                           need_fps=False)
    # Negative clips are judged with or without a frame rate here, as before;
    # labelled ones need one (``_truth`` already skips those without).
    labelled_set = {c for c in judged if c not in negative_set}

    # Events at the operating point, every chosen clip at once.
    ev = _events_at(A, src, rule.conf, rule.k, rule.n, rule.gap, _frames_in(A, chosen))
    event_list = _event_dicts(A, ev, peaks, rule, src.box_ok)
    by_clip: dict[int, list[dict]] = {}
    for c, event in zip(ev.clip.tolist(), event_list):
        by_clip.setdefault(c, []).append(event)

    # The sweep, on the clips it judges: false alarms on negative clips, and
    # incidents caught / false alarms on labelled ones.
    sweep_confs = sweep_points(run.prediction_floor, rule.conf)
    sweep = {c: 0 for c in sweep_confs}
    labelled_sweep = {c: [0, 0, np.zeros(0)] for c in sweep_confs}
    inc = _Incidents({c: judged[c] for c in labelled_set})
    sweep_in = _frames_in(A, negative_set | labelled_set)
    is_negative = np.zeros(len(A.sizes), dtype=bool)
    if negative_set:
        is_negative[list(negative_set)] = True
    for conf in sweep_confs:
        at = _events_at(A, src, conf, rule.k, rule.n, rule.gap, sweep_in)
        on_negative = is_negative[at.clip] if len(at) else np.zeros(0, dtype=bool)
        sweep[conf] = int(on_negative.sum())
        if len(inc):
            hit, caught, latency = _score(at, inc)
            labelled_sweep[conf] = [int(caught.sum()), int((~hit & ~on_negative).sum()),
                                    latency[caught]]
        else:
            labelled_sweep[conf][1] = int((~on_negative).sum())

    clips = []
    classes_seen: set[str] = set()
    negative_hours = 0.0
    negative_events = 0
    negative_alert_s = 0.0
    false_alarms_by_class: dict[str, int] = {}
    stride = run.frame_stride
    fps_seen = None
    all_incidents: list[dict] = []
    all_tracks: list[dict] = []
    labelled_clips = 0
    labelled_false = 0
    quiet_hours = 0.0
    incident_hours = 0.0
    total_hours = 0.0

    for c, video_id in enumerate(A.video_ids):
        if c not in chosen:
            continue
        header = A.headers[c]
        summary = run.results.get(str(video_id), {})
        negative = c in negative_set
        classes_seen.update(A.names[x] for x in A.present[c].tolist())
        found = by_clip.get(c, [])
        seconds = _seconds(A, c)
        alert_s = sum(e["end"] - e["start"] for e in found)
        fps_seen = fps_seen or header.get("fps")
        lo, hi = int(A.first[c]), int(A.last[c]) + 1

        clip_incidents = None
        clip_false, clip_quiet_h = None, None
        if c in labelled_set:
            labelled_clips += 1
            spans = judged[c]
            clip_incidents, false_here = score_incidents(spans, found)
            for incident in clip_incidents:
                incident["video_id"] = video_id
            all_incidents.extend(clip_incidents)
            labelled_false += false_here
            busy = _busy(spans, seconds)
            quiet_hours += max(0.0, seconds - busy) / 3600.0
            incident_hours += min(busy, seconds) / 3600.0
            clip_false, clip_quiet_h = false_here, max(0.0, seconds - busy) / 3600.0
            if c in labels_at:
                name = header.get("video_name") or summary.get("name", "")
                for entry in track_metrics(header, _track_frames(A, c, rule), labels_at[c], rule):
                    all_tracks.append({**entry, "video_id": video_id, "clip": name})

        if negative:
            negative_hours += seconds / 3600.0
            negative_events += len(found)
            negative_alert_s += alert_s
            clip_false, clip_quiet_h = len(found), seconds / 3600.0
            for event in found:
                for cls in event["classes"]:
                    false_alarms_by_class[cls] = false_alarms_by_class.get(cls, 0) + 1

        hours = seconds / 3600.0
        total_hours += hours
        clips.append({
            "video_id": video_id,
            "name": header.get("video_name") or summary.get("name", ""),
            "negative": negative,
            "fps": header.get("fps"),
            "stride": header.get("stride"),
            "duration_s": round(seconds, 2),
            "frames_scored": int(A.sizes[c]),
            "errors": int(A.err[lo:hi].sum()),
            "alerts": len(found),
            "alerts_per_hour": round(len(found) / hours, 2) if hours else None,
            "alert_share": round(alert_s / seconds, 4) if seconds else None,
            "false_alarms": clip_false,
            "false_alarms_per_hour": (round(clip_false / clip_quiet_h, 2)
                                      if clip_false is not None and clip_quiet_h else None),
            "events": found,
            "incidents": clip_incidents,
            "timeline": _clip_timeline(A, c, peaks) if timelines else None,
            "error_times": A.t[lo:hi][A.err[lo:hi]].tolist() if timelines else None,
        })

    labelled = None
    if gt is not None:
        caught = [i for i in all_incidents if i["caught"]]
        latencies = [i["latency"] for i in caught]
        found_tracks = [t for t in all_tracks if t["first_found"] is not None]
        all_quiet = negative_hours + quiet_hours
        labelled = {
            "annotator": gt,
            "kind": "segments" if use_segments else "tracks",
            "clips": labelled_clips,
            "incidents": len(all_incidents),
            "caught": len(caught),
            "event_recall": (round(len(caught) / len(all_incidents), 4)
                             if all_incidents else None),
            "latency": {
                "median": _median(latencies),
                "max": max(latencies) if latencies else None,
                "mean": round(sum(latencies) / len(latencies), 3) if latencies else None,
            },
            "false_alarms": labelled_false,
            "quiet_hours": round(quiet_hours, 7),
            # Negative clips and the quiet stretches of labelled ones together:
            # every second of footage where an alert would have been wrong.
            "all_quiet_hours": round(all_quiet, 7),
            "all_false_alarms": negative_events + labelled_false,
            "all_per_hour": (round((negative_events + labelled_false) / all_quiet, 2)
                             if all_quiet else None),
            "tracks": sorted(all_tracks, key=lambda t: (t["recall"], t["clip"], t["number"])),
            "track_summary": {
                "tracks": len(all_tracks),
                "found": len(found_tracks),
                "mean_recall": (round(sum(t["recall"] for t in all_tracks) / len(all_tracks), 4)
                                if all_tracks else None),
                "median_time_to_detect": _median(
                    [t["time_to_detect"] for t in found_tracks]),
                "dropouts": sum(t["dropouts"] for t in all_tracks),
            },
            "operating": [
                {"conf": c,
                 "event_recall": (round(hit / len(all_incidents), 4)
                                  if all_incidents else None),
                 "false_alarms": sweep[c] + false_at,
                 "per_hour": (round((sweep[c] + false_at) / all_quiet, 2)
                              if all_quiet else None),
                 "median_latency": _median_rounded(lat)}
                for c, (hit, false_at, lat) in sorted(labelled_sweep.items())
            ],
        }

    # Where the run's footage went: negative clips, labelled clips split into
    # time with an object on screen and quiet time, and clips with no ground
    # truth (no labels picked, or none for that clip) that judge nothing.
    footage = {
        "total_hours": round(total_hours, 7),
        "negative_hours": round(negative_hours, 7),
        "positive_hours": round(incident_hours, 7) if gt is not None else None,
        "labelled_quiet_hours": round(quiet_hours, 7) if gt is not None else None,
        "unjudged_hours": round(max(0.0, total_hours - negative_hours
                                    - incident_hours - quiet_hours), 7),
    }

    return {
        "labelled": labelled,
        "footage": footage,
        "rule": {"conf": rule.conf, "k": rule.k, "n": rule.n, "gap": rule.gap,
                 "min_area": rule.min_area, "iou": rule.iou, "per_track": rule.per_track,
                 "classes": sorted(rule.classes) if rule.classes is not None else None,
                 "window_s": rule.window_s(stride, fps_seen) if fps_seen else None},
        "classes": sorted(classes_seen),
        "floor": run.prediction_floor,
        "tracking": _tracking_summary(A, src, rule, chosen) if rule.per_track else None,
        "negative": {
            "clips": sum(1 for c in clips if c["negative"]),
            "hours": round(negative_hours, 7),
            "false_alarms": negative_events,
            "per_hour": (round(negative_events / negative_hours, 2)
                         if negative_hours else None),
            "alert_share": (round(negative_alert_s / (negative_hours * 3600), 4)
                            if negative_hours else None),
            "by_class": dict(sorted(false_alarms_by_class.items(),
                                    key=lambda kv: (-kv[1], kv[0]))),
            "sweep": [
                {"conf": c, "false_alarms": count,
                 "per_hour": round(count / negative_hours, 2) if negative_hours else None}
                for c, count in sorted(sweep.items())
            ],
        },
        "clips": clips,
    }


def _tracking_summary(A, src, rule: Rule, chosen) -> dict:
    """How many tracked objects the chosen clips hold at the rule's confidence,
    and how many of them alone reach k of n somewhere."""
    P, key = src.at(rule.conf, _frames_in(A, chosen))
    targets = np.unique(key) if len(key) else np.zeros(0, dtype=np.int64)
    alerting = 0
    if len(P) >= rule.k:
        if rule.k == 1:
            alerting = len(targets)
        else:
            lo, anchor = P[rule.k - 1:], P[:len(P) - rule.k + 1]
            ok = (key[:len(P) - rule.k + 1] == key[rule.k - 1:]) & (lo - anchor <= rule.n - 1)
            alerting = len(np.unique(key[rule.k - 1:][ok]))
    tracker = next((h.get("tracker") for h in A.headers if h.get("tracker")), None)
    return {"targets": int(len(targets)), "alerting": int(alerting), "tracker": tracker}


def frame_boxes(run, video_id: int) -> dict:
    """One clip's stored boxes for the player overlay: ``{"interval", "frames":
    [[t, [[class, conf, cx, cy, w, h], …]], …]}``. Thresholding is the page's,
    against the rule it is showing."""
    path = video_eval.predictions_path(run, video_id)
    header, frames = load(path)
    return {
        "interval": frame_interval(header),
        "frames": [[f["t"], f.get("b", [])] for f in frames],
    }


def render_frame(run, video, frame_index: int, rule: Rule,
                 max_height: int = 360) -> bytes | None:
    """JPEG of one source frame with the boxes the rule counts drawn on it —
    the thumbnail an alert is reviewed by. ``None`` if the frame cannot be read."""
    import cv2

    from videos.services.inference import draw_boxes

    _header, frames = load(video_eval.predictions_path(run, video.pk))
    record = next((f for f in frames if f["f"] == frame_index), None)
    capture = cv2.VideoCapture(str(video.path()))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, image = capture.read()
    finally:
        capture.release()
    if not ok or image is None:
        return None

    height, width = image.shape[:2]
    if height > max_height:
        image = cv2.resize(image, (round(width * max_height / height), max_height),
                           interpolation=cv2.INTER_AREA)
    boxes = [
        {"class_name": cls, "confidence": conf, "cx": cx, "cy": cy, "w": w, "h": h}
        for cls, conf, cx, cy, w, h in (record or {}).get("b", ())
        if conf >= rule.conf and w * h >= rule.min_area
        and (rule.classes is None or cls in rule.classes)
    ]
    draw_boxes(image, boxes)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return encoded.tobytes() if ok else None
