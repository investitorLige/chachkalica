"""The GPU pool: placement, no double-booking, and surviving lost machines/workers."""

from datetime import timedelta
from unittest import mock

import requests
from django.db import IntegrityError, transaction
from django.test import TestCase
from django.utils import timezone

from training import jobs, scheduler_jobs
from training.models import BuildNode, GpuAssignment, GpuJob, TrainingRun, TrainingSettings
from training.services import scheduler

LOCAL_HEALTH = {"status": "ok", "active": 0,
                "gpu": {"name": "NVIDIA GeForce RTX 4090", "total_mb": 24564}}


def healthy_node(name, *, vram_mb=24564, active=0, busy=False, gpu="RTX 4090"):
    return BuildNode.objects.create(
        name=name, base_url=f"10.0.0.{BuildNode.objects.count() + 10}",
        gpu_name=gpu, last_status=BuildNode.OK, last_seen_at=timezone.now(),
        last_health={"status": "ok", "busy": busy, "total_mem_mb": vram_mb,
                     "compute": {"enabled": True,
                                 "trainer": {"reachable": True, "active": active}}},
    )


class PoolTestCase(TestCase):
    def setUp(self):
        self.ts = TrainingSettings.load()
        patcher = mock.patch("training.services.runner.health", return_value=dict(LOCAL_HEALTH))
        self.local_health = patcher.start()
        self.addCleanup(patcher.stop)
        enq = mock.patch.object(scheduler, "enqueue_worker")
        self.enqueue_worker = enq.start()
        self.addCleanup(enq.stop)
        kick = mock.patch.object(scheduler, "kick")
        kick.start()
        self.addCleanup(kick.stop)

    def run_row(self, **kw):
        return TrainingRun.objects.create(config_yaml_path="/x.yaml", **kw)

    def dispatch(self):
        with self.captureOnCommitCallbacks(execute=True):
            return scheduler.dispatch()

    def where(self, job):
        a = job.assignments.filter(active=True).first()
        return a.slot_key if a else None


class SubmitTests(PoolTestCase):
    def test_submit_queues_the_row(self):
        run = self.run_row()
        job = scheduler.submit(run, resume=True)
        run.refresh_from_db()
        self.assertEqual(run.status, TrainingRun.QUEUED)
        self.assertEqual((job.status, job.kind, job.resume), ("pending", "train", True))

    def test_resubmitting_a_waiting_row_replaces_its_job(self):
        run = self.run_row()
        first = scheduler.submit(run)
        second = scheduler.submit(run, priority=5)
        first.refresh_from_db()
        self.assertEqual(first.status, GpuJob.CANCELLED)
        self.assertEqual(scheduler.active_job(run), second)

    def test_a_row_on_a_gpu_cannot_be_queued_again(self):
        run = self.run_row()
        scheduler.submit(run)
        self.dispatch()
        with self.assertRaises(scheduler.AlreadyRunning):
            scheduler.submit(run)

    def test_multi_gpu_is_refused_for_now(self):
        with self.assertRaises(ValueError):
            scheduler.submit(self.run_row(), gpus=(2, 3))


class DispatchTests(PoolTestCase):
    def test_jobs_spread_over_free_gpus_biggest_first_remote_before_local(self):
        big = healthy_node("big", vram_mb=24564)
        small = healthy_node("small", vram_mb=16376, gpu="RTX 4080 SUPER")
        a, b, c, d = (scheduler.submit(self.run_row()) for _ in range(4))
        self.assertEqual(len(self.dispatch()), 3)
        for job in (a, b, c, d):
            job.refresh_from_db()
        self.assertEqual(self.where(a), f"node:{big.pk}")
        self.assertEqual(self.where(b), f"node:{small.pk}")
        self.assertEqual(self.where(c), GpuAssignment.LOCAL)
        self.assertEqual(d.status, GpuJob.PENDING)
        self.assertEqual(self.enqueue_worker.call_count, 3)
        run_a = a.target
        self.assertEqual(run_a.node, big)

    def test_the_local_off_switch_keeps_this_box_out(self):
        self.ts.pool_use_local_gpu = False
        self.ts.save()
        job = scheduler.submit(self.run_row())
        self.assertEqual(self.dispatch(), [])
        job.refresh_from_db()
        self.assertEqual(job.status, GpuJob.PENDING)

    def test_a_pinned_job_waits_for_its_machine_and_does_not_block_others(self):
        node = healthy_node("n1")
        pinned = scheduler.submit(self.run_row(), pin=scheduler.LOCAL)
        self.local_health.return_value = {**LOCAL_HEALTH, "active": 1}  # busy outside the pool
        other = scheduler.submit(self.run_row())
        self.dispatch()
        pinned.refresh_from_db()
        other.refresh_from_db()
        self.assertEqual(pinned.status, GpuJob.PENDING)
        self.assertEqual(self.where(other), f"node:{node.pk}")

    def test_a_big_job_skips_small_gpus(self):
        healthy_node("small", vram_mb=16376)
        self.ts.pool_use_local_gpu = False
        self.ts.save()
        job = scheduler.submit(self.run_row(), min_vram_gb=24)
        self.assertEqual(self.dispatch(), [])
        big = healthy_node("big", vram_mb=24564)
        self.dispatch()
        job.refresh_from_db()
        self.assertEqual(self.where(job), f"node:{big.pk}")

    def test_stale_or_busy_nodes_are_not_used(self):
        stale = healthy_node("stale")
        stale.last_seen_at = timezone.now() - timedelta(hours=1)
        stale.save()
        healthy_node("trt", busy=True)
        healthy_node("manual", active=1)
        self.ts.pool_use_local_gpu = False
        self.ts.save()
        scheduler.submit(self.run_row())
        self.assertEqual(self.dispatch(), [])

    def test_higher_priority_goes_first(self):
        self.ts.pool_use_local_gpu = True
        low = scheduler.submit(self.run_row())
        high = scheduler.submit(self.run_row(), priority=10)
        self.dispatch()
        low.refresh_from_db()
        high.refresh_from_db()
        self.assertEqual(self.where(high), GpuAssignment.LOCAL)
        self.assertEqual(low.status, GpuJob.PENDING)

    def test_a_paused_row_drops_its_waiting_job(self):
        run = self.run_row()
        job = scheduler.submit(run)
        run.status = TrainingRun.PAUSED
        run.save()
        self.ts.pool_use_local_gpu = False
        self.ts.save()
        self.dispatch()
        job.refresh_from_db()
        self.assertEqual(job.status, GpuJob.CANCELLED)

    def test_a_gpu_cannot_be_given_to_two_jobs(self):
        j1 = scheduler.submit(self.run_row())
        j2 = scheduler.submit(self.run_row())
        GpuAssignment.objects.create(job=j1, slot_key="local")
        with self.assertRaises(IntegrityError), transaction.atomic():
            GpuAssignment.objects.create(job=j2, slot_key="local")

    def test_paused_dispatching_starts_nothing(self):
        self.ts.pool_paused = True
        self.ts.save()
        scheduler.submit(self.run_row())
        self.assertEqual(self.dispatch(), [])


class FinishTests(PoolTestCase):
    def started(self, **kw):
        run = self.run_row()
        job = scheduler.submit(run, **kw)
        self.dispatch()
        job, lease = scheduler.take_lease(job.pk, attach=False)
        return run, job, lease

    def test_ok_frees_the_gpu_for_the_next_job(self):
        run, job, lease = self.started()
        waiting = scheduler.submit(self.run_row())
        scheduler.finish(job.pk, "ok", lease=lease)
        job.refresh_from_db()
        self.assertEqual(job.status, GpuJob.DONE)
        self.assertFalse(GpuAssignment.objects.filter(job=job, active=True).exists())
        self.dispatch()
        waiting.refresh_from_db()
        self.assertEqual(self.where(waiting), GpuAssignment.LOCAL)

    def test_a_lost_machine_requeues_the_run_as_a_resume(self):
        run, job, lease = self.started()
        scheduler.finish(job.pk, "lost", "this box's trainer stopped answering", lease=lease)
        job.refresh_from_db()
        run.refresh_from_db()
        self.assertEqual((job.status, job.resume, job.resets), (GpuJob.PENDING, True, 1))
        self.assertEqual(run.status, TrainingRun.QUEUED)
        self.assertIn("Resuming from the last checkpoint", run.last_error)

    def test_too_many_resets_fail_the_run(self):
        run, job, lease = self.started()
        GpuJob.objects.filter(pk=job.pk).update(resets=5)
        scheduler.finish(job.pk, "lost", "gone", lease=lease)
        job.refresh_from_db()
        run.refresh_from_db()
        self.assertEqual(job.status, GpuJob.FAILED)
        self.assertEqual(run.status, TrainingRun.ERROR)

    def test_a_busy_gpu_backs_off(self):
        _run, job, lease = self.started()
        scheduler.finish(job.pk, "busy", "busy", lease=lease)
        job.refresh_from_db()
        self.assertEqual(job.status, GpuJob.PENDING)
        self.assertGreater(job.not_before, timezone.now())
        self.assertEqual(self.dispatch(), [])  # not before the back-off

    def test_out_of_memory_on_a_small_gpu_retries_on_a_big_one(self):
        self.ts.pool_use_local_gpu = False
        self.ts.save()
        healthy_node("small", vram_mb=16376)
        run, job, lease = self.started()
        scheduler.finish(job.pk, "error", "torch.OutOfMemoryError: CUDA out of memory.",
                         lease=lease)
        job.refresh_from_db()
        self.assertEqual((job.status, job.min_vram_gb, job.attempts), (GpuJob.PENDING, 24, 1))

    def test_a_plain_error_fails(self):
        _run, job, lease = self.started()
        scheduler.finish(job.pk, "error", "KeyError: 'boxes'", lease=lease)
        job.refresh_from_db()
        self.assertEqual(job.status, GpuJob.FAILED)

    def test_a_stale_worker_cannot_finish_the_job(self):
        _run, job, lease = self.started()
        _job, new_lease = scheduler.take_lease(job.pk, attach=True)
        self.assertIsNone(scheduler.finish(job.pk, "ok", lease=lease))
        job.refresh_from_db()
        self.assertEqual(job.status, GpuJob.RUNNING)
        scheduler.finish(job.pk, "ok", lease=new_lease)
        job.refresh_from_db()
        self.assertEqual(job.status, GpuJob.DONE)


class ReconcileTests(PoolTestCase):
    def test_a_job_whose_worker_died_is_reattached(self):
        run = self.run_row()
        job = scheduler.submit(run)
        self.dispatch()
        scheduler.take_lease(job.pk, attach=False)
        GpuJob.objects.filter(pk=job.pk).update(
            heartbeat_at=timezone.now() - timedelta(seconds=scheduler.HEARTBEAT_STALE + 5))
        self.enqueue_worker.reset_mock()
        with mock.patch.object(scheduler, "_rq_waiting", return_value=False):
            out = scheduler.reconcile()
        self.assertEqual(out, {job.pk: "re-attached"})
        self.enqueue_worker.assert_called_once_with(job.pk, attach=True)
        job.refresh_from_db()
        self.assertEqual(job.lease, "")  # the dead worker can no longer finish it

    def test_a_fresh_heartbeat_or_a_still_queued_worker_is_left_alone(self):
        job = scheduler.submit(self.run_row())
        self.dispatch()
        self.enqueue_worker.reset_mock()
        self.assertEqual(scheduler.reconcile(), {})  # heartbeat set at dispatch
        GpuJob.objects.filter(pk=job.pk).update(
            heartbeat_at=timezone.now() - timedelta(hours=1))
        with mock.patch.object(scheduler, "_rq_waiting", return_value=True):
            self.assertEqual(scheduler.reconcile(), {})
        self.enqueue_worker.assert_not_called()

    def test_the_legacy_sweep_leaves_pool_rows_alone(self):
        from training.services import reconcile

        run = self.run_row()
        scheduler.submit(run)
        self.assertEqual(reconcile.reconcile_run(run), "pool")


class WorkerTests(PoolTestCase):
    """``run_gpu_job``: runs the ordinary job in pool mode and reports the outcome."""

    def started(self):
        run = self.run_row()
        job = scheduler.submit(run)
        self.dispatch()
        return run, job

    def test_a_lost_trainer_requeues_instead_of_failing(self):
        run, job = self.started()
        with mock.patch.object(jobs, "run_training",
                               side_effect=jobs.TrainerLost("node went away")):
            scheduler_jobs.run_gpu_job(job.pk)
        job.refresh_from_db()
        self.assertEqual((job.status, job.resets, job.resume), (GpuJob.PENDING, 1, True))

    def test_ok_finishes_the_job(self):
        run, job = self.started()
        with mock.patch.object(jobs, "run_training", return_value={"status": "ok"}) as rt:
            scheduler_jobs.run_gpu_job(job.pk)
        rt.assert_called_once_with(run.pk, resume=False, scheduled=True, attach=False)
        job.refresh_from_db()
        self.assertEqual(job.status, GpuJob.DONE)

    def test_a_paused_run_ends_cancelled(self):
        run, job = self.started()
        with mock.patch.object(jobs, "run_training", return_value={"status": "paused"}):
            scheduler_jobs.run_gpu_job(job.pk)
        job.refresh_from_db()
        self.assertEqual(job.status, GpuJob.CANCELLED)

    def test_a_finished_job_is_not_run_again(self):
        run, job = self.started()
        GpuJob.objects.filter(pk=job.pk).update(status=GpuJob.DONE)
        with mock.patch.object(jobs, "run_training") as rt:
            out = scheduler_jobs.run_gpu_job(job.pk)
        rt.assert_not_called()
        self.assertEqual(out["status"], "skipped")


class PoolModeJobTests(TestCase):
    """``training.jobs`` in pool mode: a machine going away is TrainerLost, not an error."""

    def setUp(self):
        self.run = TrainingRun.objects.create(config_yaml_path="/x.yaml", output_dir="/tmp/none")
        sleep = mock.patch("training.jobs.time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def test_a_trainer_with_no_record_is_lost(self):
        with mock.patch.object(jobs, "_stage"), \
                mock.patch("training.services.runner.launch"), \
                mock.patch("training.services.runner.fetch_status",
                           return_value={"status": "unknown"}), \
                mock.patch("training.services.ingest.is_complete", return_value=False):
            with self.assertRaises(jobs.TrainerLost):
                jobs.run_training(self.run.pk, scheduled=True)
        self.run.refresh_from_db()
        self.assertNotEqual(self.run.status, TrainingRun.ERROR)

    def test_silence_past_the_grace_period_is_lost(self):
        state = {"silent_since": -10_000.0, "grace": 60}
        with mock.patch("training.services.runner.fetch_status",
                        side_effect=requests.ConnectionError("refused")):
            with self.assertRaises(jobs.TrainerLost):
                jobs._poll(jobs.runner.fetch_status, self.run, state)

    def test_a_blip_inside_the_grace_period_is_ridden_out(self):
        state = {}
        with mock.patch("training.services.runner.fetch_status",
                        side_effect=requests.ConnectionError("refused")):
            self.assertIsNone(jobs._poll(jobs.runner.fetch_status, self.run, state))
        self.assertIn("silent_since", state)

    def test_attach_follows_without_launching(self):
        self.run.status = TrainingRun.RUNNING
        self.run.save()
        with mock.patch.object(jobs, "_stage") as stage, \
                mock.patch("training.services.runner.launch") as launch, \
                mock.patch("training.services.runner.fetch_status",
                           return_value={"status": "ok"}), \
                mock.patch.object(jobs, "finalize_success", return_value={"status": "ok"}):
            out = jobs.run_training(self.run.pk, scheduled=True, attach=True)
        stage.assert_not_called()
        launch.assert_not_called()
        self.assertEqual(out["status"], "ok")

    def test_a_busy_gpu_hands_the_job_back(self):
        resp = mock.Mock(status_code=409)
        busy = requests.HTTPError(response=resp)
        with mock.patch.object(jobs, "_stage"), \
                mock.patch("training.services.runner.launch", side_effect=busy):
            with self.assertRaises(jobs.SlotBusy):
                jobs.run_training(self.run.pk, scheduled=True)

    def test_a_down_node_at_launch_is_lost_not_an_error(self):
        with mock.patch.object(jobs, "_stage",
                               side_effect=requests.ConnectionError("no route")):
            with self.assertRaises(jobs.TrainerLost):
                jobs.run_training(self.run.pk, scheduled=True)

    def test_outside_the_pool_a_lost_run_still_errors_the_row(self):
        with mock.patch.object(jobs, "_stage"), \
                mock.patch("training.services.runner.launch"), \
                mock.patch("training.services.runner.fetch_status",
                           return_value={"status": "unknown"}), \
                mock.patch("training.services.ingest.is_complete", return_value=False):
            out = jobs.run_training(self.run.pk)
        self.assertEqual(out["status"], "error")


class OverviewTests(PoolTestCase):
    def test_the_console_pool_picture_shows_each_gpu_and_the_queue(self):
        from console.summary import _gpu_pool_view

        node = healthy_node("n1")
        running = scheduler.submit(self.run_row())
        self.dispatch()
        scheduler.submit(self.run_row(), pin=node)  # waits behind the busy node
        scheduler.submit(self.run_row(), pin=node)
        view = _gpu_pool_view()
        self.assertEqual(view["type"], "gpu_pool")
        by_key = {s["key"]: s for s in view["slots"]}
        self.assertEqual(by_key[f"node:{node.pk}"]["job"]["id"], running.pk)
        self.assertIsNone(by_key["local"]["job"])
        self.assertEqual(view["waiting"], 2)
        self.assertEqual([j["position"] for j in view["queue"]], [1, 2])
