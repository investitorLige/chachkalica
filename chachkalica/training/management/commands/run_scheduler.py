"""The GPU pool's heartbeat: refresh node health, re-attach orphaned jobs, dispatch.

Runs forever as its own compose service (``scheduler``)::

    python manage.py run_scheduler

Every ``--interval`` seconds it dispatches queued jobs onto free GPUs; every
``--health-every`` passes it also pings the build nodes and re-attaches jobs
whose worker died. Once an hour it runs the legacy stranded-run sweep
(``reconcile_training``) for rows the pool does not own. All state is in
Postgres, so the loop can be restarted (or this box rebooted) at any time.
"""

from __future__ import annotations

import logging
import signal
import time

from django.core.management.base import BaseCommand
from django.db import close_old_connections, connection
from django.db.migrations.executor import MigrationExecutor

from training.services import reconcile, scheduler

logger = logging.getLogger(__name__)

LEGACY_SWEEP_EVERY = 3600


def _pending_migrations() -> int:
    executor = MigrationExecutor(connection)
    return len(executor.migration_plan(executor.loader.graph.leaf_nodes()))


class Command(BaseCommand):
    help = "Run the GPU pool scheduler loop (node health, re-attach, dispatch)."

    def add_arguments(self, parser):
        parser.add_argument("--interval", type=float, default=5.0,
                            help="Seconds between dispatch passes (default 5).")
        parser.add_argument("--health-every", type=int, default=3,
                            help="Ping nodes and reconcile every N passes (default 3).")
        parser.add_argument("--once", action="store_true", help="One full pass, then exit.")

    def handle(self, *args, interval: float, health_every: int, once: bool, **options):
        stop = {"now": False}

        def _stop(signum, frame):  # noqa: ARG001
            stop["now"] = True

        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)

        self.stdout.write(f"GPU pool scheduler: dispatch every {interval:g}s, "
                          f"health/reconcile every {health_every} passes")
        # web runs `migrate` on start; on a fresh install (or a deploy that adds
        # columns) wait for it instead of failing every pass on missing columns.
        waited = False
        while not stop["now"]:
            close_old_connections()
            try:
                pending = _pending_migrations()
            except Exception:  # noqa: BLE001 - DB not reachable yet
                pending = -1
            if pending == 0:
                break
            if not waited:
                self.stdout.write("waiting for migrations (web runs migrate)...")
                waited = True
            time.sleep(3)
        if waited:
            self.stdout.write("migrations applied, starting")
        n = 0
        last_sweep = time.monotonic()
        while not stop["now"]:
            close_old_connections()
            try:
                if n % max(1, health_every) == 0:
                    scheduler.refresh_nodes()
                    reattached = scheduler.reconcile()
                    if reattached:
                        logger.warning("re-attached %s", reattached)
                started = scheduler.dispatch()
                if started:
                    self.stdout.write(f"dispatched {started}")
                if time.monotonic() - last_sweep >= LEGACY_SWEEP_EVERY:
                    last_sweep = time.monotonic()
                    reconcile.reconcile_all()
            except Exception:  # noqa: BLE001 - the loop must survive anything
                logger.exception("scheduler pass failed")
            n += 1
            if once:
                break
            slept = 0.0
            while slept < interval and not stop["now"]:
                time.sleep(0.5)
                slept += 0.5
        self.stdout.write("GPU pool scheduler stopped")
