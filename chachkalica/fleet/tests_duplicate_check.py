import os
import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from fleet import jobs
from fleet.models import Dataset, FleetSettings, ImageFingerprint
from fleet.services import overlap as overlap_svc


class _InlineQueue:
    """Stands in for the rq queue: runs each job on the spot, records the calls."""

    def __init__(self):
        self.calls = []

    def enqueue(self, func, *args, job_timeout=None, **kwargs):
        self.calls.append((func.__name__, args, kwargs))
        return func(*args, **kwargs)


class DuplicateCheckTests(TestCase):
    """The duplicate check queued for each new dataset, and its fingerprint cache."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)
        fs.save()

    def tearDown(self):
        self.tmp.cleanup()

    def _dataset(self, name: str) -> Dataset:
        (self.src / name).mkdir(parents=True)
        return Dataset.objects.create(name=name, storage_type=Dataset.LOCAL)

    @staticmethod
    def _photo(seed: int):
        rng = np.random.default_rng(seed)
        noise = rng.integers(0, 255, size=(40, 40), dtype=np.uint8)
        big = cv2.resize(noise, (320, 320), interpolation=cv2.INTER_CUBIC)
        return cv2.GaussianBlur(big, (9, 9), 0)

    def _write(self, dataset: Dataset, filename: str, image) -> Path:
        path = self.src / dataset.name / filename
        cv2.imwrite(str(path), image)
        return path

    def _copy(self, source: Path, dataset: Dataset, filename: str) -> Path:
        path = self.src / dataset.name / filename
        path.write_bytes(source.read_bytes())
        return path

    def _run_check(self, dataset: Dataset) -> _InlineQueue:
        queue = _InlineQueue()
        with mock.patch.object(jobs.django_rq, "get_queue", return_value=queue):
            jobs.enqueue_duplicate_check(dataset.pk)
        return queue

    # ------------------------------------------------------------ fingerprints
    def test_unchanged_images_are_served_from_the_cache(self):
        ds = self._dataset("ds")
        self._write(ds, "a.jpg", self._photo(1))
        first = overlap_svc.fingerprint_dataset(ds)

        with mock.patch.object(overlap_svc, "_md5_of_file") as md5:
            second = overlap_svc.fingerprint_dataset(ds)

        md5.assert_not_called()
        self.assertEqual([(fp["md5"], fp["dhash"]) for fp in first],
                         [(fp["md5"], fp["dhash"]) for fp in second])

    def test_changed_image_is_rehashed_and_removed_one_forgotten(self):
        ds = self._dataset("ds")
        changed = self._write(ds, "a.jpg", self._photo(1))
        removed = self._write(ds, "b.jpg", self._photo(2))
        overlap_svc.fingerprint_dataset(ds)

        self._write(ds, "a.jpg", self._photo(3))
        stat = changed.stat()
        os.utime(changed, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
        removed.unlink()
        prints = overlap_svc.fingerprint_dataset(ds)

        self.assertEqual(prints[0]["md5"], overlap_svc._md5_of_file(changed))
        self.assertEqual(list(ImageFingerprint.objects.values_list("image", flat=True)), ["a.jpg"])

    def test_high_bit_dhash_survives_the_signed_column(self):
        ds = self._dataset("ds")
        self._write(ds, "a.jpg", self._photo(1))
        high = (1 << 64) - 3
        with mock.patch.object(overlap_svc, "_dhash_of", return_value=high):
            overlap_svc.fingerprint_dataset(ds)

        self.assertLess(ImageFingerprint.objects.get().dhash, 0)
        self.assertEqual(overlap_svc.fingerprint_dataset(ds)[0]["dhash"], high)

    # -------------------------------------------------------------------- job
    def test_new_dataset_sharing_an_image_flags_both_sides_as_shared(self):
        old = self._dataset("old")
        shared = self._write(old, "a.jpg", self._photo(1))
        self._write(old, "b.jpg", self._photo(2))
        new = self._dataset("new")
        self._copy(shared, new, "copy.jpg")
        self._write(new, "c.jpg", self._photo(3))

        queue = self._run_check(new)

        new.refresh_from_db()
        old.refresh_from_db()
        # No repeats of their own, so both are "only in other datasets".
        self.assertEqual(new.dup_status, Dataset.DUP_SHARED)
        self.assertEqual(new.dup_summary["intra_extra"], 0)
        self.assertEqual(new.dup_summary["overlaps"],
                         [{"dataset_id": old.pk, "name": "old", "images": 1, "exact": 1, "near": 0}])
        # The overlap is symmetric, so the other side was re-checked — once.
        self.assertEqual(old.dup_status, Dataset.DUP_SHARED)
        self.assertEqual([call[0] for call in queue.calls], ["check_dataset_duplicates"] * 2)

    def test_repeat_inside_one_dataset_is_reported(self):
        ds = self._dataset("ds")
        first = self._write(ds, "a.jpg", self._photo(1))
        self._copy(first, ds, "a_again.jpg")

        self._run_check(ds)

        ds.refresh_from_db()
        self.assertEqual(ds.dup_status, Dataset.DUP_FOUND)
        self.assertEqual(ds.dup_summary["intra_extra"], 1)
        self.assertEqual(ds.dup_summary["overlaps"], [])

    def test_repeats_inside_outrank_sharing(self):
        old = self._dataset("old")
        shared = self._write(old, "a.jpg", self._photo(1))
        new = self._dataset("new")
        self._copy(shared, new, "copy.jpg")
        mine = self._write(new, "b.jpg", self._photo(2))
        self._copy(mine, new, "b_again.jpg")

        self._run_check(new)

        new.refresh_from_db()
        old.refresh_from_db()
        self.assertEqual(new.dup_status, Dataset.DUP_FOUND)
        self.assertEqual(old.dup_status, Dataset.DUP_SHARED)

    def test_unrelated_datasets_are_duplicate_free(self):
        one, two = self._dataset("one"), self._dataset("two")
        self._write(one, "a.jpg", self._photo(1))
        self._write(two, "b.jpg", self._photo(2))

        self._run_check(two)

        two.refresh_from_db()
        self.assertEqual(two.dup_status, Dataset.DUP_CLEAN)

    def test_rows_sharing_a_folder_share_the_verdict_and_never_match_each_other(self):
        ds = self._dataset("ds")
        self._write(ds, "a.jpg", self._photo(1))
        twin = Dataset.objects.create(name="ds", storage_type=Dataset.LOCAL)

        self._run_check(twin)

        self.assertEqual(set(Dataset.objects.values_list("dup_status", flat=True)),
                         {Dataset.DUP_CLEAN})

    def test_dataset_without_a_folder_is_not_checkable(self):
        ds = Dataset.objects.create(name="ghost", storage_type=Dataset.LOCAL)

        self._run_check(ds)

        ds.refresh_from_db()
        self.assertEqual(ds.dup_status, Dataset.DUP_UNSUPPORTED)

    def test_prune_rechecks_both_sides(self):
        old = self._dataset("old")
        shared = self._write(old, "a.jpg", self._photo(1))
        new = self._dataset("new")
        self._copy(shared, new, "copy.jpg")
        self._write(new, "c.jpg", self._photo(3))
        self._run_check(new)

        queue = _InlineQueue()
        with mock.patch.object(jobs.django_rq, "get_queue", return_value=queue):
            jobs.prune_overlap_selection({new.pk: ["copy.jpg"]})

        new.refresh_from_db()
        old.refresh_from_db()
        self.assertEqual(new.dup_status, Dataset.DUP_CLEAN)
        self.assertEqual(old.dup_status, Dataset.DUP_CLEAN)

    def test_kept_dataset_stays_kept_and_is_never_pruned(self):
        old = self._dataset("old")
        shared = self._write(old, "a.jpg", self._photo(1))
        new = self._dataset("new")
        copy = self._copy(shared, new, "copy.jpg")
        new.dup_keep = True
        new.save()

        self._run_check(new)
        new.refresh_from_db()
        old.refresh_from_db()
        self.assertEqual(new.dup_status, Dataset.DUP_KEPT)
        self.assertEqual(len(new.dup_summary["overlaps"]), 1)
        # The kept side holds its copies on purpose, so the other one isn't
        # flagged for them — but still lists them apart.
        self.assertEqual(old.dup_status, Dataset.DUP_CLEAN)
        self.assertEqual(old.dup_summary["overlaps"], [])
        self.assertEqual([e["name"] for e in old.dup_summary["kept_overlaps"]], ["new"])

        queue = _InlineQueue()
        with mock.patch.object(jobs.django_rq, "get_queue", return_value=queue):
            jobs.prune_overlap_selection({new.pk: ["copy.jpg"]})
            jobs.prune_intra_duplicates(new.pk)
        self.assertTrue(copy.exists())

    def test_prune_shared_skips_copies_in_kept_datasets(self):
        old = self._dataset("old")
        shared = self._write(old, "a.jpg", self._photo(1))
        new = self._dataset("new")
        self._copy(shared, new, "copy.jpg")
        Dataset.objects.filter(pk=new.pk).update(dup_keep=True)

        with mock.patch.object(jobs, "enqueue_duplicate_check"):
            jobs.prune_shared_with_others(old.pk)
        self.assertTrue(shared.exists())

    def test_toggling_keep_rechecks_the_datasets_it_overlaps(self):
        from fleet.admin import DatasetAdmin

        old = self._dataset("old")
        shared = self._write(old, "a.jpg", self._photo(1))
        new = self._dataset("new")
        self._copy(shared, new, "copy.jpg")
        self._run_check(new)
        old.refresh_from_db()
        self.assertEqual(old.dup_status, Dataset.DUP_SHARED)

        queue = _InlineQueue()
        with mock.patch.object(jobs.django_rq, "get_queue", return_value=queue):
            DatasetAdmin._set_dup_keep(["new"], True)
        old.refresh_from_db()
        new.refresh_from_db()
        self.assertEqual(new.dup_status, Dataset.DUP_KEPT)
        self.assertEqual(old.dup_status, Dataset.DUP_CLEAN)

        with mock.patch.object(jobs.django_rq, "get_queue", return_value=queue):
            DatasetAdmin._set_dup_keep(["new"], False)
        old.refresh_from_db()
        self.assertEqual(old.dup_status, Dataset.DUP_SHARED)

    # ---------------------------------------------------------------- signals
    def test_adding_a_dataset_queues_its_check(self):
        with mock.patch.object(jobs, "enqueue_duplicate_check") as enqueue:
            with self.captureOnCommitCallbacks(execute=True):
                ds = Dataset.objects.create(name="fresh", storage_type=Dataset.LOCAL)
            with self.captureOnCommitCallbacks(execute=True):
                ds.save()  # an edit, not an add

        enqueue.assert_called_once_with(ds.pk)

    def test_deleting_a_dataset_rechecks_those_that_overlapped_it(self):
        old = self._dataset("old")
        new = self._dataset("new")
        new.dup_status = Dataset.DUP_FOUND
        new.dup_summary = {"intra_extra": 0, "overlaps": [{"dataset_id": old.pk, "name": "old",
                                                           "images": 1, "exact": 1, "near": 0}]}
        new.save()

        with mock.patch.object(jobs, "enqueue_duplicate_check") as enqueue, \
                mock.patch("fleet.signals.datasets_svc.teardown_project", return_value={}):
            with self.captureOnCommitCallbacks(execute=True):
                old.delete()

        enqueue.assert_called_once_with(new.pk, recheck_peers=False)

    # ------------------------------------------------------------------ admin
    def _login_admin(self):
        get_user_model().objects.create_superuser(username="admin", email="a@example.com", password="pw")
        self.client.login(username="admin", password="pw")

    def test_duplicates_page_lists_overlaps_and_opens_the_resolve_report(self):
        self._login_admin()
        old = self._dataset("old")
        shared = self._write(old, "a.jpg", self._photo(1))
        new = self._dataset("new")
        self._copy(shared, new, "copy.jpg")
        self._run_check(new)
        url = reverse("admin:fleet_dataset_duplicates", args=[new.pk])

        changelist = self.client.get(reverse("admin:fleet_dataset_changelist"))
        self.assertContains(changelist, url)

        page = self.client.get(url)
        self.assertContains(page, "Resolve…")
        self.assertContains(page, "old")

        report = self.client.post(url, {
            "action": "check_overlapping_images",
            "_selected_action": [str(new.pk), str(old.pk)],
        })
        self.assertTemplateUsed(report, "admin/fleet/dataset_overlaps.html")
        self.assertEqual(report.context["grouped"]["group_count"], 1)

    def test_prune_shared_button_deletes_only_this_datasets_shared_copies(self):
        self._login_admin()
        old = self._dataset("old")
        shared = self._write(old, "a.jpg", self._photo(1))
        other = self._dataset("other")
        also = self._write(other, "b.jpg", self._photo(2))
        new = self._dataset("new")
        copy = self._copy(shared, new, "copy.jpg")
        copy_b = self._copy(also, new, "copy_b.jpg")
        mine = self._write(new, "c.jpg", self._photo(3))
        self._run_check(new)
        url = reverse("admin:fleet_dataset_duplicates", args=[new.pk])
        self.assertContains(self.client.get(url), "Prune everything shared with other datasets")

        queue = _InlineQueue()
        with mock.patch.object(jobs.django_rq, "get_queue", return_value=queue):
            self.client.post(url, {"action": "prune_shared"})

        self.assertFalse(copy.exists())
        self.assertFalse(copy_b.exists())
        self.assertTrue(mine.exists())
        self.assertTrue(shared.exists())
        self.assertTrue(also.exists())
        new.refresh_from_db()
        old.refresh_from_db()
        self.assertEqual(new.dup_status, Dataset.DUP_CLEAN)
        self.assertEqual(old.dup_status, Dataset.DUP_CLEAN)

    def test_duplicates_page_returns_to_the_folder_it_was_opened_from(self):
        self._login_admin()
        ds = self._dataset("ds")
        first = self._write(ds, "a.jpg", self._photo(1))
        self._copy(first, ds, "a_again.jpg")
        self._run_check(ds)
        changelist = reverse("admin:fleet_dataset_changelist")
        url = reverse("admin:fleet_dataset_duplicates", args=[ds.pk]) + "?_changelist_filters=folder%3D7"

        page = self.client.get(url)
        self.assertEqual(page.context["changelist_url"], changelist + "?folder=7")

        # Its prune form posts back to the same URL, so the folder survives the
        # review page's Back link and the redirect after queueing.
        review = self.client.post(url, {"action": "check_duplicate_images",
                                        "_selected_action": [str(ds.pk)]})
        self.assertEqual(review.context["back_url"], url)
        with mock.patch("fleet.admin._queue"):
            done = self.client.post(url, {"action": "check_duplicate_images", "apply": "1",
                                          "_selected_action": [str(ds.pk)], "prune": [str(ds.pk)]})
        self.assertRedirects(done, url, fetch_redirect_response=False)

    def test_keep_as_is_button_toggles_the_flag_and_status(self):
        self._login_admin()
        old = self._dataset("old")
        shared = self._write(old, "a.jpg", self._photo(1))
        new = self._dataset("new")
        self._copy(shared, new, "copy.jpg")
        self._run_check(new)
        url = reverse("admin:fleet_dataset_duplicates", args=[new.pk])

        self.assertContains(self.client.get(url), "Keep as is")
        self.client.post(url, {"action": "keep"})
        new.refresh_from_db()
        self.assertTrue(new.dup_keep)
        self.assertEqual(new.dup_status, Dataset.DUP_KEPT)
        self.assertContains(self.client.get(url), "Stop keeping as is")

        self.client.post(url, {"action": "unkeep"})
        new.refresh_from_db()
        self.assertFalse(new.dup_keep)
        self.assertEqual(new.dup_status, Dataset.DUP_SHARED)  # what its last check earns
