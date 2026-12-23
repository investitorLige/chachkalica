"""Building video test sets — see :class:`videos.models.VideoTestSet`."""

from __future__ import annotations

from django.db import transaction


def make_test_set(name: str, videos, *, include=(), selected_negative: bool = False,
                  classes_text: str = "", description: str = ""):
    """A new test set of ``videos`` plus every clip of the ``include`` sets.

    Negatives are per set, so they are carried over from each included set
    (a clip negative there stays negative here), and ``selected_negative``
    marks every one of ``videos`` negative too. Classes default to the
    included sets' classes, first-seen order. Returns ``(test_set, summary)``.
    """
    from videos.models import VideoTestSet

    include = list(include)
    if not classes_text.strip():
        classes = []
        for other in include:
            for cls in other.class_names():
                if cls not in classes:
                    classes.append(cls)
        classes_text = "\n".join(classes)

    members: dict[int, object] = {}
    negatives: set[int] = set()
    for other in include:
        for video in other.videos.all():
            members.setdefault(video.pk, video)
        negatives |= other.negative_ids()
    for video in videos:
        members.setdefault(video.pk, video)
        if selected_negative:
            negatives.add(video.pk)

    with transaction.atomic():
        test_set = VideoTestSet.objects.create(
            name=name, classes_text=classes_text, description=description)
        test_set.videos.set(list(members.values()))
        test_set.negative_videos.set([members[pk] for pk in negatives if pk in members])
    return test_set, {"videos": len(members), "negative": len(negatives & set(members))}
