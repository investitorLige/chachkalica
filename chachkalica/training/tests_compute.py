"""Running jobs on a full build node: what gets staged, how syncs diff, routing."""

import io
import os
import tarfile
import tempfile
import time
from pathlib import Path
from unittest import mock

from django.contrib.admin.sites import AdminSite
from django.contrib.auth import get_user_model
from django.test import RequestFactory, TestCase, override_settings

from training.models import BuildNode, TrainingRun
from training.services import compute, runner


class _Roots:
    """Point the module's shared roots at a temp tree for one test."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = self.tmp.name
        self.data = os.path.join(base, "data")
        self.models = os.path.join(base, "models")
        os.makedirs(os.path.join(self.data, "hf_cache", "hub"))
        os.makedirs(self.models)
        self.patches = [
            mock.patch.object(compute, "DATA_ROOT", self.data),
            mock.patch.object(compute, "MODELS_ROOT", self.models),
            mock.patch.object(compute, "ROOTS", (self.data, self.models)),
            mock.patch.object(compute, "HF_HUB", os.path.join(self.data, "hf_cache", "hub")),
        ]

    def __enter__(self):
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def file(self, rel, data=b"x", root=None):
        path = os.path.join(root or self.data, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Path(path).write_bytes(data)
        return path


class PlanTests(TestCase):
    def test_dataset_dirs_checkpoints_and_their_onnx_siblings(self):
        with _Roots() as r:
            images = os.path.dirname(r.file("source/ds/images/a.jpg"))
            ckpt = r.file("training/runs/x/best.pt")
            onnx = r.file("training/runs/x/best.onnx")
            meta = r.file("training/runs/x/best.meta.json")
            r.file("training/runs/x/best.engine")
            last = r.file("training/runs/x/last.pt")
            plan = compute.plan_inputs({"images": images, "model": {"ckpt": ckpt}})
        self.assertIn(images, plan.roots)
        self.assertTrue({ckpt, onnx, meta} <= plan.roots)
        self.assertNotIn(last, plan.roots, "a different stem is a different file")
        self.assertFalse(any(p.endswith(".engine") for p in plan.roots))

    def test_engine_is_swapped_for_the_onnx_beside_it(self):
        with _Roots() as r:
            engine = r.file("models_people/detector.engine")
            onnx = r.file("models_people/detector.onnx")
            r.file("models_people/detector.meta.json")
            plan = compute.plan_inputs({"detector": {"checkpoint": engine}})
            rewritten = compute._rewrite({"detector": {"checkpoint": engine}}, plan.rewrites)
        self.assertEqual(rewritten["detector"]["checkpoint"], onnx)
        self.assertIn(onnx, plan.roots)

    def test_engine_without_onnx_is_refused_up_front(self):
        with _Roots() as r:
            engine = r.file("exports/m.engine")
            with self.assertRaises(compute.ComputeError) as ctx:
                compute.plan_inputs({"checkpoint_path": engine})
        self.assertIn("only loads on the GPU that built it", str(ctx.exception))

    def test_output_dir_top_level_dirs_and_missing_paths(self):
        with _Roots() as r:
            out = os.path.dirname(r.file("training/runs/eval-1/x.json"))
            source = os.path.dirname(os.path.dirname(r.file("source/ds/a.jpg")))
            plan = compute.plan_inputs(
                {"output_dir": out, "root": source, "gone": r.data + "/source/nope"},
                skip=[out])
        self.assertNotIn(out, plan.roots)
        self.assertNotIn(source, plan.roots, "a whole category is never one job's input")
        self.assertIn(r.data + "/source/nope", plan.missing)

    def test_hf_repos_named_or_small_and_models_root(self):
        with _Roots() as r:
            hub = compute.HF_HUB
            r.file("models--ustc--dfine-small/blobs/a", b"x" * 10, root=hub)
            r.file("models--big--llm/blobs/a", b"x" * 100, root=hub)
            r.file("rtdetr_gun_B/config.json", root=r.models)
            r.file("people/detector.engine", root=r.models)
            with mock.patch.object(compute, "HF_SMALL_REPO_BYTES", 50):
                implicit = compute.plan_inputs({})
                named = compute.plan_inputs({"weights": "big/llm"})
        self.assertIn(hub + "/models--ustc--dfine-small", implicit.roots)
        self.assertNotIn(hub + "/models--big--llm", implicit.roots)
        self.assertIn(hub + "/models--big--llm", named.roots)
        self.assertIn(r.models + "/rtdetr_gun_B", implicit.roots)


class _FakeNode:
    name = "n1"
    api_url = "http://node:8300"
    token = "t"


class StageTests(TestCase):
    def test_uploads_only_what_differs_and_deletes_what_is_gone(self):
        with _Roots() as r:
            same = r.file("source/ds/images/same.jpg")
            changed = r.file("source/ds/images/changed.jpg", b"new")
            new = r.file("source/ds/images/new.jpg")
            ds = os.path.dirname(same)
            st = os.stat(same)
            remote = {
                "files": {
                    same: [st.st_size, int(st.st_mtime)],
                    changed: [1, 0],
                    ds + "/deleted_here.jpg": [1, 0],
                },
                "links": {},
            }
            posts = []

            def fake_post(node, path, body, timeout=None):
                posts.append((path, body))
                return remote if path == "/compute/manifest" else {}

            def fake_upload(node, paths, extras=None):
                for path in paths:  # the node now holds it as it is here
                    st = os.stat(path)
                    remote["files"][path] = [st.st_size, int(st.st_mtime)]

            plan = compute.Plan(roots={ds})
            with mock.patch.object(compute, "_post", side_effect=fake_post), \
                    mock.patch.object(compute, "_upload_batch", side_effect=fake_upload) as upload:
                stats = compute.stage(_FakeNode(), plan, extras={"/x.yaml": b"a"})
        uploaded = [p for call in upload.call_args_list for p in call.args[1]]
        self.assertEqual(sorted(uploaded), sorted([changed, new]))
        self.assertIn(("/compute/delete", {"paths": [ds + "/deleted_here.jpg"]}), posts)
        self.assertEqual(upload.call_args_list[-1].args[2], {"/x.yaml": b"a"})
        self.assertEqual(stats["uploaded"], 2)
        self.assertEqual(stats["deleted"], 1)

    def _stage_with_node(self, r, arrives):
        """Stage one model file through a fake node whose copy of it, after each
        upload, is whatever ``arrives(attempt, size, mtime)`` says."""
        onnx = r.file("training/runs/exports/triton/sources/m/model.onnx", b"x" * 1000)
        remote = {"files": {}, "links": {}}
        attempts = []

        def fake_post(node, path, body, timeout=None):
            return remote if path == "/compute/manifest" else {}

        def fake_upload(node, paths, extras=None):
            attempts.append(list(paths))
            for path in paths:
                st = os.stat(path)
                remote["files"][path] = arrives(len(attempts), st.st_size, int(st.st_mtime))

        plan = compute.Plan()
        compute._add_file(plan, onnx)
        with mock.patch.object(compute, "_post", side_effect=fake_post), \
                mock.patch.object(compute, "_upload_batch", side_effect=fake_upload):
            compute.stage(_FakeNode(), plan)
        return onnx, attempts

    def test_a_copy_cut_short_is_sent_again(self):
        with _Roots() as r:
            onnx, attempts = self._stage_with_node(
                r, lambda n, size, mtime: [size if n > 1 else 545, mtime])
        self.assertEqual(attempts, [[onnx], [onnx]])

    def test_a_copy_that_never_arrives_intact_fails_the_staging(self):
        with _Roots() as r:
            with self.assertRaises(compute.ComputeError) as ctx:
                self._stage_with_node(r, lambda n, size, mtime: [545, mtime])
        self.assertIn("did not arrive intact", str(ctx.exception))

    def test_batches_split_by_size(self):
        with mock.patch.object(compute, "BATCH_BYTES", 10):
            batches = list(compute._batches(["a", "b", "c"], {"a": 6, "b": 6, "c": 1}))
        self.assertEqual(batches, [["a"], ["b", "c"]])


class PullTests(TestCase):
    def _tar(self, files):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:") as tar:
            for path, data in files.items():
                info = tarfile.TarInfo(path.lstrip("/"))
                info.size = len(data)
                info.mtime = 1_700_000_000
                tar.addfile(info, io.BytesIO(data))
        return buf.getvalue()

    def test_pull_copies_changed_files_and_skips_unsettled_ones(self):
        with _Roots() as r:
            out = r.data + "/training/runs/run-1"
            fresh = out + "/last.pt"
            done = out + "/results.yaml"
            remote = {"files": {done: [4, 1_700_000_000], fresh: [3, int(time.time())]},
                      "links": {}}
            requested = []

            class Resp:
                status_code = 200

                def __init__(self, body):
                    self.body = body

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def iter_content(self, chunk_size):
                    yield self.body

            def fake_requests_post(url, json=None, **kw):
                requested.extend(json["paths"])
                return Resp(self._tar({p: b"done" for p in json["paths"]}))

            with mock.patch.object(compute, "_post", return_value=remote), \
                    mock.patch.object(compute.requests, "post", side_effect=fake_requests_post):
                copied = compute.pull(_FakeNode(), out, settle=30)
            self.assertEqual(copied, 1)
            self.assertEqual(requested, [done])
            self.assertEqual(Path(done).read_bytes(), b"done")
            self.assertEqual(int(os.stat(done).st_mtime), 1_700_000_000)

    def test_pull_refuses_members_outside_the_directory(self):
        with _Roots() as r:
            out = r.data + "/training/runs/run-1"
            os.makedirs(out)
            tar_path = Path(r.tmp.name) / "evil.tar"
            tar_path.write_bytes(self._tar({r.data + "/source/ds/x.jpg": b"no"}))
            with self.assertRaises(compute.ComputeError):
                compute._extract_local(tar_path, out)


class RoutingTests(TestCase):
    def test_runs_with_a_node_go_to_its_fc_proxy_with_its_token(self):
        node = BuildNode.objects.create(base_url="10.0.0.5", token="secret")
        run = TrainingRun.objects.create(config_yaml_path="/app/data/c.yaml", node=node)
        url, headers = runner._target(run)
        self.assertEqual(url, "http://10.0.0.5:8300/fc")
        self.assertEqual(headers, {"Authorization": "Bearer secret"})

    def test_runs_without_a_node_stay_local(self):
        run = TrainingRun.objects.create(config_yaml_path="/app/data/c.yaml")
        url, headers = runner._target(run)
        self.assertEqual(headers, {})
        self.assertNotIn("/fc", url)

    def test_blank_token_falls_back_to_the_shared_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            token_file = Path(tmp) / "node_token"
            token_file.write_text("shared-123\n")
            node = BuildNode.objects.create(base_url="10.0.0.6")
            with mock.patch.dict(os.environ, {"BUILDNODE_TOKEN_FILE": str(token_file)}):
                from training.services.buildnode import _headers

                self.assertEqual(_headers(node), {"Authorization": "Bearer shared-123"})


class AddressTests(TestCase):
    def test_bare_ip_becomes_a_url_and_a_name(self):
        node = BuildNode.objects.create(base_url=" 192.0.2.40 ")
        self.assertEqual(node.base_url, "http://192.0.2.40:8300")
        self.assertEqual(node.name, "192-0-2-40")
        again = BuildNode.objects.create(base_url="192.0.2.40")
        self.assertEqual(again.name, "192-0-2-40-2")

    def test_full_urls_and_ports_are_kept(self):
        self.assertEqual(BuildNode.normalize_address("http://gpu-box:9000/"),
                         "http://gpu-box:9000")
        self.assertEqual(BuildNode.normalize_address("gpu-box:9000"), "http://gpu-box:9000")
        self.assertEqual(BuildNode.normalize_address("https://gpu-box"),
                         "https://gpu-box:8300")


class LaunchRetryTests(TestCase):
    def test_a_busy_node_is_waited_out(self):
        import requests

        from training import jobs

        node = BuildNode.objects.create(base_url="10.0.0.7")
        run = TrainingRun.objects.create(config_yaml_path="/x.yaml", node=node)
        busy = requests.HTTPError(response=mock.Mock(status_code=409))
        launch = mock.Mock(side_effect=[busy, busy, {"status": "running"}])
        with mock.patch.object(jobs.time, "sleep"):
            result = jobs._launch(run, launch, resume=True)
        self.assertEqual(result, {"status": "running"})
        self.assertEqual(launch.call_count, 3)
        launch.assert_called_with(run, resume=True)

    def test_other_errors_are_not_retried(self):
        import requests

        from training import jobs

        node = BuildNode.objects.create(base_url="10.0.0.8")
        run = TrainingRun.objects.create(config_yaml_path="/x.yaml", node=node)
        launch = mock.Mock(side_effect=requests.HTTPError(response=mock.Mock(status_code=400)))
        with self.assertRaises(requests.HTTPError):
            jobs._launch(run, launch)
        self.assertEqual(launch.call_count, 1)


class RunTrainingOnNodeTests(TestCase):
    def test_stage_launch_poll_collect(self):
        from training import jobs

        node = BuildNode.objects.create(base_url="10.0.0.9")
        run = TrainingRun.objects.create(config_yaml_path="/x.yaml", output_dir="/o", node=node)
        with mock.patch.object(jobs.compute, "stage_yaml_job", return_value={}) as stage, \
                mock.patch.object(jobs.runner, "launch") as launch, \
                mock.patch.object(jobs.runner, "fetch_status", return_value={"status": "ok"}), \
                mock.patch.object(jobs.compute.NodeSync, "collect") as collect, \
                mock.patch.object(jobs.ingest, "ingest_run", return_value={}), \
                mock.patch.object(jobs.autoeval, "schedule_test_evals", return_value=[]), \
                mock.patch.object(jobs.crop_review, "needs_review", return_value=False):
            result = jobs.run_training(run.pk)
        stage.assert_called_once_with(node, "/x.yaml", "/o")
        launch.assert_called_once()
        collect.assert_called_once_with(release_after=True)
        self.assertEqual(result["status"], "ok")

    def test_local_runs_never_touch_the_compute_layer(self):
        from training import jobs

        run = TrainingRun.objects.create(config_yaml_path="/x.yaml", output_dir="/o")
        with mock.patch.object(jobs.compute, "stage_yaml_job") as stage, \
                mock.patch.object(jobs.compute, "pull") as pull, \
                mock.patch.object(jobs.runner, "launch"), \
                mock.patch.object(jobs.runner, "fetch_status", return_value={"status": "ok"}), \
                mock.patch.object(jobs.ingest, "ingest_run", return_value={}), \
                mock.patch.object(jobs.autoeval, "schedule_test_evals", return_value=[]), \
                mock.patch.object(jobs.crop_review, "needs_review", return_value=False):
            jobs.run_training(run.pk)
        stage.assert_not_called()
        pull.assert_not_called()

    def test_a_failed_collect_fails_the_run_and_says_where_the_output_is(self):
        from training import jobs

        node = BuildNode.objects.create(base_url="10.0.0.10")
        run = TrainingRun.objects.create(config_yaml_path="/x.yaml", output_dir="/o", node=node)
        with mock.patch.object(jobs.compute, "pull", side_effect=OSError("disk full")), \
                mock.patch.object(jobs.compute, "release") as release, \
                mock.patch.object(jobs.ingest, "ingest_run") as ingest:
            result = jobs.finalize_success(run)
        run.refresh_from_db()
        self.assertEqual(result["status"], "error")
        self.assertEqual(run.status, TrainingRun.ERROR)
        self.assertIn("still on the node", run.last_error)
        release.assert_not_called()
        ingest.assert_not_called()


@override_settings(ROOT_URLCONF="fleetsite.urls")
class RunOnNodeActionTests(TestCase):
    def setUp(self):
        from training.admin import TrainingRunAdmin

        self.admin = TrainingRunAdmin(TrainingRun, AdminSite())
        self.user = get_user_model().objects.create_superuser("a", "a@x.io", "pw")
        self.node = BuildNode.objects.create(base_url="10.0.0.11")

    def _request(self, data):
        from django.contrib.messages.storage.fallback import FallbackStorage

        request = RequestFactory().post("/", data)
        request.user = self.user
        request.session = {}
        request._messages = FallbackStorage(request)
        return request

    def test_form_then_apply_pins_the_node_and_queues_resume(self):
        from training.services import scheduler

        run = TrainingRun.objects.create(config_yaml_path="/x.yaml", status=TrainingRun.PAUSED)
        qs = TrainingRun.objects.filter(pk=run.pk)
        form = self.admin.run_on_node(self._request({"action": "run_on_node"}), qs)
        self.assertEqual(form.template_name, "admin/training/run_on_node.html")

        with mock.patch.object(compute, "require_compute"):
            self.admin.run_on_node(self._request(
                {"action": "run_on_node", "apply": "1", "node": self.node.pk, "mode": "resume"}),
                qs)
        run.refresh_from_db()
        self.assertEqual(run.status, TrainingRun.QUEUED)
        job = scheduler.active_job(run)
        self.assertEqual(job.pinned_node, self.node)
        self.assertTrue(job.resume)

    def test_blank_placement_means_any_free_gpu(self):
        from training.services import scheduler

        run = TrainingRun.objects.create(config_yaml_path="/x.yaml", status=TrainingRun.PAUSED)
        self.admin.run_on_node(self._request({"action": "run_on_node", "apply": "1", "node": ""}),
                               TrainingRun.objects.filter(pk=run.pk))
        job = scheduler.active_job(run)
        self.assertIsNone(job.pinned_node)
        self.assertFalse(job.pin_local)

    def test_a_running_run_is_left_alone(self):
        from training.models import GpuJob

        run = TrainingRun.objects.create(config_yaml_path="/x.yaml", status=TrainingRun.RUNNING)
        with mock.patch.object(compute, "require_compute"):
            self.admin.run_on_node(self._request(
                {"action": "run_on_node", "apply": "1", "node": self.node.pk}),
                TrainingRun.objects.filter(pk=run.pk))
        self.assertFalse(GpuJob.objects.exists())

    def test_a_build_only_node_is_refused_before_anything_is_queued(self):
        from training.models import GpuJob

        run = TrainingRun.objects.create(config_yaml_path="/x.yaml")
        with mock.patch.object(compute, "require_compute",
                               side_effect=compute.ComputeError("build-only")):
            self.admin.run_on_node(self._request(
                {"action": "run_on_node", "apply": "1", "node": self.node.pk}),
                TrainingRun.objects.filter(pk=run.pk))
        self.assertFalse(GpuJob.objects.exists())
        run.refresh_from_db()
        self.assertIsNone(run.node)


class RunOnFieldTests(TestCase):
    """The "Run on" select on the forms that create and queue jobs."""

    def _post(self, data):
        return RequestFactory().post("/", data)

    def test_blank_means_this_box(self):
        from training.node_actions import node_from_form

        self.assertEqual(node_from_form(self._post({})), (None, None))

    def test_a_node_is_checked_before_anything_is_created(self):
        from training.node_actions import node_from_form

        node = BuildNode.objects.create(base_url="10.0.0.20")
        with mock.patch.object(compute, "require_compute") as check:
            self.assertEqual(node_from_form(self._post({"run_on": node.pk})), (node, None))
        check.assert_called_once_with(node)
        with mock.patch.object(compute, "require_compute",
                               side_effect=compute.ComputeError("build-only")):
            self.assertEqual(node_from_form(self._post({"run_on": node.pk})),
                             (None, "build-only"))

    def test_a_retired_node_is_refused(self):
        from training.node_actions import node_from_form

        node = BuildNode.objects.create(base_url="10.0.0.21", status=BuildNode.RETIRED)
        node_, error = node_from_form(self._post({"run_on": node.pk}))
        self.assertIsNone(node_)
        self.assertIn("gone or retired", error)

    def test_the_include_lists_active_nodes(self):
        from django.template.loader import render_to_string

        from training.node_actions import run_on_context

        self.assertEqual(render_to_string("admin/training/_run_on.html", run_on_context()).strip(), "")
        BuildNode.objects.create(base_url="10.0.0.22")
        html = render_to_string("admin/training/_run_on.html", run_on_context())
        self.assertIn('name="run_on"', html)
        self.assertIn("This box (local trainer)", html)
        self.assertIn("10-0-0-22", html)

    def test_the_pool_include_defaults_to_any_free_gpu(self):
        from django.template.loader import render_to_string

        from training.node_actions import pin_from_form, run_on_context
        from training.services import scheduler

        html = render_to_string("admin/training/_run_on.html", run_on_context(pool=True))
        self.assertIn("Any free GPU (pool)", html)
        self.assertIn('value="local"', html)
        self.assertEqual(pin_from_form(self._post({})), (scheduler.AUTO, None))
        self.assertEqual(pin_from_form(self._post({"run_on": "local"})), (scheduler.LOCAL, None))


class GenerateRunOnNodeTests(TestCase):
    def test_generate_run_queues_the_run_pinned_to_the_chosen_node(self):
        from django.contrib.messages.storage.fallback import FallbackStorage

        from training.admin import ExperimentAdmin
        from training.models import Experiment

        node = BuildNode.objects.create(base_url="10.0.0.23")
        experiment = Experiment.objects.create(name="exp-node")
        admin_ = ExperimentAdmin(Experiment, AdminSite())
        request = RequestFactory().post("/", {"apply": "1", "run_on": node.pk})
        request.user = get_user_model().objects.create_superuser("b", "b@x.io", "pw")
        request.session = {}
        request._messages = FallbackStorage(request)
        from training.services import scheduler

        with mock.patch.object(compute, "require_compute"), \
                mock.patch("training.admin.config_gen.write_config", return_value=("/c.yaml", "")):
            admin_.generate_run(request, Experiment.objects.filter(pk=experiment.pk))
        run = TrainingRun.objects.get(experiment=experiment)
        self.assertEqual(run.status, TrainingRun.QUEUED)
        self.assertEqual(scheduler.active_job(run).pinned_node, node)
