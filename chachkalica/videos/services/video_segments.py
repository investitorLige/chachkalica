"""Incidents marked by hand on a clip's timeline — ground truth for *when*.

Between a negative clip (nothing ever) and boxes tracked on every frame
(:mod:`videos.services.video_labels`) sits the question an alert is actually
judged on: was something happening at this moment? A segment answers it with a
class and a start and end time, marked on the "Mark incidents" page.

A clip's segments count as ground truth only once ``Video.incidents_marked``
is set: until then the stretches nobody marked are "not looked at", not
"quiet", and scoring them would charge every unmarked incident as a false
alarm. Video evals read them as ``gt=@segments`` (see
:mod:`videos.services.video_analytics`).
"""

from __future__ import annotations

from django.db import transaction

#: The ground-truth key for segments on the alerts page. Not a possible
#: annotator name: those are bare Label Studio usernames.
SEGMENTS_GT = "@segments"

MAX_SEGMENTS = 2000
MAX_LABEL = 255
MAX_NOTE = 512


def class_choices(video) -> list[str]:
    """Classes offered when marking ``video``: those of every test set it is
    in, plus any label its segments already use."""
    names: list[str] = []
    for test_set in video.test_sets.all():
        for name in test_set.class_names():
            if name not in names:
                names.append(name)
    for label in video.segments.values_list("label", flat=True).distinct():
        if label not in names:
            names.append(label)
    return names


def serialize(video) -> list[dict]:
    return [{"id": s.pk, "label": s.label, "start": s.start, "end": s.end, "note": s.note}
            for s in video.segments.all()]


def parse(items, duration: float | None = None) -> tuple[list[dict], str | None]:
    """Validate a posted segment list; ``(clean, None)`` or ``([], message)``."""
    if not isinstance(items, list):
        return [], "Expected a list of segments."
    if len(items) > MAX_SEGMENTS:
        return [], f"At most {MAX_SEGMENTS} segments per clip."
    clean = []
    for number, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            return [], f"Segment {number} is not an object."
        label = str(item.get("label") or "").strip()
        note = str(item.get("note") or "").strip()
        try:
            start, end = float(item.get("start")), float(item.get("end"))
        except (TypeError, ValueError):
            return [], f"Segment {number}: start and end must be numbers."
        if not label:
            return [], f"Segment {number}: choose a class."
        if len(label) > MAX_LABEL or len(note) > MAX_NOTE:
            return [], f"Segment {number}: class or note too long."
        if start < 0 or end <= start:
            return [], f"Segment {number}: needs 0 ≤ start < end (got {start:.2f}–{end:.2f})."
        if duration and start >= duration:
            return [], (f"Segment {number}: starts at {start:.2f} s, after the clip's end "
                        f"({duration:.2f} s).")
        if duration:
            end = min(end, duration)
        clean.append({"label": label, "start": round(start, 3), "end": round(end, 3),
                      "note": note})
    clean.sort(key=lambda s: (s["start"], s["end"]))
    return clean, None


@transaction.atomic
def replace(video, segments: list[dict], *, complete: bool, user=None) -> None:
    """Make ``segments`` (already :func:`parse`-d) the clip's whole set."""
    from videos.models import VideoSegment

    video.segments.all().delete()
    VideoSegment.objects.bulk_create([
        VideoSegment(video=video, created_by=user, **segment) for segment in segments])
    video.incidents_marked = complete
    video.save(update_fields=["incidents_marked", "updated_at"])


def marked_video_ids(video_ids, negative_ids=()) -> set[int]:
    """Clips with every incident marked, leaving out ``negative_ids`` (a
    negative clip already says "nothing, ever")."""
    from videos.models import Video

    marked = set(Video.objects.filter(pk__in=list(video_ids), incidents_marked=True)
                 .values_list("pk", flat=True))
    return marked - set(negative_ids)


def run_marked_video_ids(run) -> set[int]:
    """:func:`marked_video_ids` over ``run``'s clips, minus the ones it scored
    as negative."""
    results = run.results or {}
    return marked_video_ids((int(k) for k in results),
                            (int(k) for k, v in results.items() if v.get("negative")))
