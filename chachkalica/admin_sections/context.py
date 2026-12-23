"""Which admin front the code running *right now* belongs to.

Tagging a row in ``SectionScopedAdmin.save_model`` only covered the admin's own
add form. Almost every real flow creates its rows somewhere else — an admin
action's ``TrainingRun.objects.create(...)``, a custom view, an RQ job the
action enqueued, a job that job enqueued — and all of those landed untagged,
i.e. visible on the main admin and invisible on the section they were started
from. So instead of tagging at each call site, the section is carried as
ambient state for the whole flow, and ``post_save`` (see apps.py) tags every
newly created row with it:

* ``SectionAdminMiddleware`` sets it for the length of a request — the
  section's slug under ``/admin/s/<slug>/``, ``MAIN`` under the plain
  ``/admin/``.
* ``admin_sections.rq.SectionQueue`` stamps it into every job enqueued while
  it's set, and ``SectionJob`` restores it while that job runs — so a job
  enqueued from a job (autoeval after training, chained evals…) inherits it too.
* Anything else (a cron'd management command, the Label Studio webhook) runs
  with it ``UNSET``; there a new row falls back to the sections of the rows it
  points at (see ``apps.py``), so e.g. an eval created by ``reconcile_training``
  for a PPE training run still lands on PPE.
"""

from contextlib import contextmanager
from contextvars import ContextVar

# Sentinels rather than None/"" so "explicitly the main admin" (don't tag, and
# don't inherit either) can't be confused with "no idea" (inherit from parents).
MAIN = "__main__"
UNSET = None

_current = ContextVar("admin_section", default=UNSET)


def current():
    """The active section slug, ``MAIN``, or ``UNSET``."""
    return _current.get()


@contextmanager
def active(value):
    token = _current.set(value)
    try:
        yield
    finally:
        _current.reset(token)
