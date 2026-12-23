"""Which queue a background job goes on when several fronts share one Redis.

CPU work runs on the front that started it, so every front but "main" has its own
``default@<front>`` and ``metrics@<front>``. GPU jobs run on nodes, and any front's
worker may follow one, so ``gpu`` is common to all.
"""

from django.conf import settings

PER_FRONT = ("default", "metrics")
MAIN = "main"


def name_for(name: str, front_id: str | None = None) -> str:
    front = settings.FRONT_ID if front_id is None else front_id
    if name not in PER_FRONT or front in ("", MAIN):
        return name
    return f"{name}@{front}"


def home_front() -> str | None:
    """The front whose machine runs Label Studio, or None when it is this one."""
    from datamachine import state as front_state

    state = front_state.load()
    home = ((state["server"] or {}).get("home") or {}).get("front_id")
    return home if state["attached"] and home and home != state["front_id"] else None


def home_queue():
    """Where jobs that start containers go: to the front that has those containers."""
    import django_rq
    from rq import Queue

    queue, home = django_rq.get_queue("default"), home_front()
    if home is None:
        return queue
    # Renaming rather than building one: the class adds this front's own name.
    queue.name = name_for("default", home)
    queue._key = f"{Queue.redis_queue_namespace_prefix}{queue.name}"
    return queue


def all_of(queue) -> list:
    """Every front's queue of the same kind as ``queue`` (itself included)."""
    from rq import Queue

    kind = queue.name.split("@")[0]
    others = [q for q in Queue.all(connection=queue.connection)
              if q.name != queue.name and q.name.split("@")[0] == kind]
    return [queue, *others]
