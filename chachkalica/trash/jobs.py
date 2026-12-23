"""Worker entry points. ``purge_expired`` is scheduled for each trash batch's
deadline (see ``services.schedule_purge``) and sweeps everything overdue."""

from trash import services


def purge_expired() -> dict:
    return services.purge_expired()
