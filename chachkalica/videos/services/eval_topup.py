"""Keep a video eval in step with its test set without scoring it all again.

A run snapshots its test set's clips when it is queued
(``VideoEvalRun.snapshot_videos``), so clips added to the set afterwards are not
in it: the run is *stale*. Topping it up adds just those clips to the run and
resumes it -- ``video_eval.run_video_eval(resume=True)`` keeps every clip that
already has a summary and a prediction file -- so only the new footage is
scored and the run's metrics then cover old and new clips together, as if it
had been queued on the set as it is now.

A clip whose negative mark changed in the set is stale too. That needs no
scoring: the mark is copied onto the run (``negative_videos`` and the clip's
``results`` summary) and the match tables are dropped so the analytics pages
rebuild against it.

Clips taken *out* of the set stay in the run: removing scored footage from a
finished run is a separate decision from scoring new footage.
"""

from __future__ import annotations

from django.utils import timezone

from videos.models import VideoEvalRun
from videos.services import video_eval, video_matches


def _membership(run) -> tuple[set[int], set[int], set[int], set[int]]:
    """``(set clips, set negatives, run clips, run negatives)`` as pk sets."""
    test_set = run.test_set
    set_ids = set(test_set.videos.values_list("pk", flat=True))
    set_neg = test_set.negative_ids() & set_ids
    run_ids = set(run.videos.values_list("pk", flat=True))
    run_neg = set(run.negative_videos.values_list("pk", flat=True))
    return set_ids, set_neg, run_ids, run_neg


def staleness(run) -> dict | None:
    """What the run is missing from its test set, or None when it is current
    (or has no test set to be compared with).

    ``{"added": [video ids], "negatives": [video ids whose mark changed]}``."""
    if not run.test_set_id:
        return None
    set_ids, set_neg, run_ids, run_neg = _membership(run)
    added = sorted(set_ids - run_ids)
    shared = set_ids & run_ids
    negatives = sorted(v for v in shared if (v in set_neg) != (v in run_neg))
    if not added and not negatives:
        return None
    return {"added": added, "negatives": negatives}


def describe(stale: dict | None) -> str:
    if not stale:
        return "current"
    parts = []
    if stale["added"]:
        n = len(stale["added"])
        parts.append(f"{n} new clip{'s' if n != 1 else ''}")
    if stale["negatives"]:
        n = len(stale["negatives"])
        parts.append(f"{n} negative mark{'s' if n != 1 else ''} changed")
    return "stale: " + ", ".join(parts)


def topup_problem(run) -> str | None:
    """Why ``run`` cannot be topped up now, or None."""
    if not run.test_set_id:
        return "it has no test set"
    if run.status not in VideoEvalRun.TERMINAL_STATUSES:
        return f"it is {run.status}"
    if staleness(run) is None:
        return "it already covers its test set"
    return None


def top_up(run) -> dict:
    """Bring the run's clips and negative marks in line with its test set.

    Returns ``{"added": [...], "negatives": [...], "needs_scoring": bool}``.
    When ``needs_scoring`` the caller queues the run with ``resume=True`` so
    only the added clips are scored; otherwise the run is already current and
    its ``finished_at`` is bumped so every cache keyed on it is dropped."""
    stale = staleness(run) or {"added": [], "negatives": []}
    set_ids, set_neg, run_ids, _run_neg = _membership(run)
    if stale["added"]:
        run.videos.add(*stale["added"])
    # Every run clip still in the set takes the set's mark; clips taken out of
    # the set keep the mark the run was scored with.
    keep_outside = set(run.negative_videos.exclude(pk__in=set_ids).values_list("pk", flat=True))
    run.negative_videos.set((set_neg & (run_ids | set(stale["added"]))) | keep_outside)

    if stale["negatives"]:
        results = run.results or {}
        for video_id in stale["negatives"]:
            entry = results.get(str(video_id))
            if entry is not None:
                entry["negative"] = video_id in set_neg
        run.results = results
        run.save(update_fields=["results"])
        _drop_match_tables(run)

    needs_scoring = bool(stale["added"])
    if not needs_scoring:
        run.finished_at = timezone.now()
        run.save(update_fields=["finished_at"])
    return {**stale, "needs_scoring": needs_scoring}


def _drop_match_tables(run) -> None:
    """A negative mark is read from ``results`` when a match table is built,
    and nothing else about the table's inputs changed: drop the tables so the
    next page visit rebuilds them."""
    scoring = video_eval.run_dir(run) / "scoring"
    if not scoring.is_dir():
        return
    for table in scoring.glob(f"*/{video_matches.MATCH_TABLE_NAME}"):
        table.unlink(missing_ok=True)
