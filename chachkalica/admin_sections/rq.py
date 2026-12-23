"""Carries the active admin section across the RQ boundary.

Wired in through ``settings.RQ`` (``QUEUE_CLASS`` / ``JOB_CLASS``), which
django-rq applies to ``django_rq.get_queue()`` and to the ``rqworker``
command alike — so none of the dozens of ``enqueue()`` call sites change. See
admin_sections/context.py for why.
"""

from django_rq.queues import DjangoRQ
from rq.job import Job

from admin_sections import context
from datamachine.queues import name_for

META_KEY = "admin_section"


def _stamp(meta):
    section = context.current()
    if section is context.UNSET or META_KEY in (meta or {}):
        return meta
    return {**(meta or {}), META_KEY: section}


class SectionQueue(DjangoRQ):
    # Each front has its own CPU queues (datamachine/queues.py).
    def __init__(self, name="default", *args, **kwargs):
        super().__init__(name_for(name), *args, **kwargs)

    # Stamped at enqueue_call time, not only in create_job: DjangoRQ may defer
    # the real enqueue to transaction.on_commit / request end, and by then the
    # request's section may no longer be the active one.
    def enqueue_call(self, *args, meta=None, **kwargs):
        return super().enqueue_call(*args, meta=_stamp(meta), **kwargs)

    # Paths that skip enqueue_call (enqueue_at, enqueue_many, …).
    def create_job(self, *args, meta=None, **kwargs):
        return super().create_job(*args, meta=_stamp(meta), **kwargs)


class SectionJob(Job):
    def perform(self):
        from datamachine.guard import wait_until_ready

        wait_until_ready()
        with context.active(self.meta.get(META_KEY, context.UNSET)):
            return super().perform()
