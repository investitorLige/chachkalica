"""DeepStream/Triton engine builds (``triton.py``): spec, capability, the
``POST /builds`` route for ``kind: triton_engine``, and the build itself against
a stand-in for ``dsrunner.build``."""

import io
import json
import os
import sys
import tarfile
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("BUILDNODE_TOKEN", "unit-test-token")

from fastapi.testclient import TestClient  # noqa: E402

from buildnode import builds, service, triton  # noqa: E402

TOKEN = {"Authorization": "Bearer unit-test-token"}
OK_INFO = {"available": True, "tensorrt_version": triton.DEEPSTREAM_TENSORRT, "error": None}


class SpecTests(unittest.TestCase):
    def test_defaults(self):
        spec = triton.parse_spec({"kind": "triton_engine", "name": "tm10_rfdetr_abc_n2"})
        self.assertEqual((spec["precision"], spec["max_batch"], spec["require_tensorrt"]),
                         ("auto", 8, triton.DEEPSTREAM_TENSORRT))

    def test_bad_values_are_refused(self):
        for bad in ({"name": "../x"}, {"name": "a b"}, {"name": "ok", "precision": "int8"},
                    {"name": "ok", "max_batch": 0}, {"name": "ok", "max_batch": "x"}):
            with self.subTest(**bad), self.assertRaises(triton.TritonSpecError):
                triton.parse_spec(bad)

    def test_a_node_on_another_tensorrt_refuses(self):
        with mock.patch.object(triton, "describe", return_value={
                "available": False, "tensorrt_version": "11.1.0.106", "error": "TensorRT 11.1"}):
            with self.assertRaises(triton.TritonSpecError):
                triton.check_available(triton.DEEPSTREAM_TENSORRT)
        with mock.patch.object(triton, "describe", return_value=OK_INFO):
            triton.check_available(triton.DEEPSTREAM_TENSORRT)


class BundleSpecTests(unittest.TestCase):
    def test_bundle_defaults(self):
        spec = triton.parse_spec({"kind": "triton_bundle", "name": "eng"})
        self.assertEqual(spec["kind"], "triton_bundle")
        self.assertEqual((spec["bundle"]["stem"], spec["bundle"]["model_name"],
                          spec["bundle"]["interval"], spec["bundle"]["threshold"]),
                         ("eng-triton", "eng", 0, 0.3))

    def test_bad_bundle_values_are_refused(self):
        for bad in ({"stem": "../x"}, {"stem": "a/b"}, {"interval": -1}, {"threshold": 2},
                    {"threshold": {"gun": "x"}}, {"tracker_yaml": 5}, {"source": []}):
            with self.subTest(**{k: str(v) for k, v in bad.items()}), \
                    self.assertRaises(triton.TritonSpecError):
                triton.parse_spec({"kind": "triton_bundle", "name": "eng", "bundle": bad})

    def test_unknown_kind_is_refused(self):
        with self.assertRaises(triton.TritonSpecError):
            triton.parse_spec({"kind": "triton_banana", "name": "eng"})

    def test_bundle_needs_the_bundle_capability(self):
        with mock.patch.object(triton, "describe", return_value={**OK_INFO, "bundle": False,
                                                                  "bundle_error": "no headers"}):
            with self.assertRaises(triton.TritonSpecError) as ctx:
                triton.check_available(triton.DEEPSTREAM_TENSORRT, bundle=True)
            self.assertIn("no headers", str(ctx.exception))
            triton.check_available(triton.DEEPSTREAM_TENSORRT)  # engine alone is fine

    def test_bundle_capability_needs_deepstream_headers(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(triton, "DS_ROOT", Path(d)):
                ok, why = triton._bundle_capability(OK_INFO)
                self.assertFalse(ok)
                self.assertIn("headers", why)
                (Path(d) / "sources" / "includes" / "nvdsinferserver").mkdir(parents=True)
                with mock.patch.object(triton.shutil, "which", return_value="/usr/bin/x"):
                    self.assertEqual(triton._bundle_capability(OK_INFO), (True, None))
        self.assertFalse(triton._bundle_capability({"available": False})[0])


class DriverTests(unittest.TestCase):
    def test_old_driver_makes_engines_unavailable(self):
        info = dict(OK_INFO)
        with mock.patch("buildnode.gpu.describe", return_value={"driver_version": "550.67"}):
            triton._check_driver(info)
        self.assertFalse(info["available"])
        self.assertIn("550.67", info["error"])

    def test_cuda13_driver_is_fine(self):
        info = dict(OK_INFO)
        with mock.patch("buildnode.gpu.describe", return_value={"driver_version": "580.196.07"}):
            triton._check_driver(info)
        self.assertTrue(info["available"])


class ProbeTests(unittest.TestCase):
    def test_health_never_blocks_on_the_probe(self):
        """/health is pinged with a 5 s timeout; the subprocess probe is slower."""
        with mock.patch.object(triton, "_described", None), \
                mock.patch.object(triton, "_probing", None), \
                mock.patch.object(triton, "_probe", side_effect=lambda: __import__("time").sleep(0.5) or OK_INFO):
            first = triton.describe()
            self.assertTrue(first.get("probing"))
            self.assertEqual(triton.describe(block=True), OK_INFO)

    def test_health_reports_the_triton_block(self):
        with mock.patch.object(triton, "describe", return_value=OK_INFO):
            body = TestClient(service.app).get("/health", headers=TOKEN).json()
        self.assertEqual(body["triton"], OK_INFO)


def _files():
    return {"model": ("model.onnx", io.BytesIO(b"onnx"), "application/octet-stream"),
            "model_meta": ("model.meta.json", io.BytesIO(b"{}"), "application/octet-stream")}


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(service.app)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patches = [
            mock.patch.object(service.gpu, "usable", return_value=True),
            mock.patch.object(service.compute, "trainer_active", return_value=False),
            mock.patch.object(service.builds.settings, "WORK_DIR", Path(self.tmp.name)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _post(self, spec):
        return self.client.post("/builds", headers=TOKEN, data={"spec": json.dumps(spec)},
                                files=_files())

    def test_triton_spec_is_routed_to_triton_and_needs_no_chachak_request(self):
        with mock.patch.object(triton, "describe", return_value=OK_INFO), \
                mock.patch.object(builds, "submit") as submit:
            submit.return_value = builds.BuildRecord(build_id="b1", name="eng", scratch=Path("/x"))
            resp = self._post({"kind": "triton_engine", "name": "eng", "max_batch": 4})
        self.assertEqual(resp.status_code, 200, resp.text)
        name, parsed, _ = submit.call_args.args
        self.assertEqual((name, parsed["kind"], parsed["max_batch"]), ("eng", "triton_engine", 4))

    def test_engine_node_refuses_chachak_bundles(self):
        with mock.patch.object(service.settings, "ROLE", "engines"), \
                mock.patch.object(builds, "submit") as submit:
            resp = self._post({"name": "x", "fmt": "engine", "request": {}})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("engine-only", resp.text)
        submit.assert_not_called()

    def test_health_reports_role_and_kinds(self):
        with mock.patch.object(service.settings, "ROLE", "engines"), \
                mock.patch.object(triton, "describe", return_value=OK_INFO):
            body = self.client.get("/health", headers=TOKEN).json()
        self.assertEqual(body["role"], "engines")
        self.assertEqual(body["build_kinds"], ["triton_engine", "triton_bundle"])

    def test_wrong_tensorrt_is_a_400_before_anything_is_saved(self):
        with mock.patch.object(triton, "describe", return_value={
                "available": False, "tensorrt_version": "11.1.0.106", "error": "TensorRT 11.1"}), \
                mock.patch.object(builds, "submit") as submit:
            resp = self._post({"kind": "triton_engine", "name": "eng"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("11.1", resp.text)
        submit.assert_not_called()
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])


FAKE_BUILD = textwrap.dedent("""
    # Stand-in for ``python -m dsrunner.build onnx repo name --precision P --max-batch N``.
    import json, sys
    from pathlib import Path
    onnx, repo, name = sys.argv[1:4]
    batch = int(sys.argv[sys.argv.index("--max-batch") + 1])
    d = Path(repo) / name
    (d / "1").mkdir(parents=True)
    (d / "1" / "model.plan").write_bytes(b"plan")
    (d / "config.pbtxt").write_text("max_batch_size: %d" % batch)
    (d / "ds_meta.json").write_text(json.dumps({
        "name": name, "precision": "fp16", "max_batch": batch, "built_s": 1.0,
        "provenance": {"tensorrt_version": TRT}}))
    print("[build] %s: fp16 engine in 1.0 s" % name)
""")


FAKE_BUNDLE = textwrap.dedent("""
    # Stand-in for dsrunner.bundle.build_bundle (use_existing): tar the engine dir.
    import json, tarfile
    from pathlib import Path
    def build_bundle(request, log=print):
        repo = Path(request["repo"])
        assert request["use_existing"] and (repo / request["engine_name"]).is_dir()
        assert (repo.parent / "parsers").exists()
        out = Path(request["output_path"]); out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out, "w:gz") as t:
            t.add(repo / request["engine_name"], arcname=out.name[:-7])
        log("[bundle] wrote %s" % out)
        return {"bundle_path": str(out), "bundle_bytes": out.stat().st_size,
                "source": request["source"], "files": {"x": 1},
                "engine_meta": json.loads((repo / request["engine_name"] / "ds_meta.json").read_text())}
""")


class RunTests(unittest.TestCase):
    """``triton.run`` against a fake ``dsrunner`` package on a temp app root."""

    def _setup(self, trt_version):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, tmp, True)
        pkg = tmp / "app" / "deepstream" / "dsrunner"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("")
        (pkg / "build.py").write_text(f"TRT = {trt_version!r}\n" + FAKE_BUILD)
        scratch = tmp / "scratch"
        (scratch / "inputs").mkdir(parents=True)
        (scratch / "inputs" / "model.onnx").write_bytes(b"onnx")
        (scratch / "inputs" / "model.meta.json").write_text("{}")
        record = builds.BuildRecord(build_id="b1", name="eng", scratch=scratch)
        spec = triton.parse_spec({"name": "eng", "max_batch": 4})
        return tmp, record, spec

    def _run(self, trt_version):
        tmp, record, spec = self._setup(trt_version)
        with mock.patch.object(triton, "APP_ROOT", tmp / "app"), \
                mock.patch.object(triton, "python", return_value=sys.executable):
            result = triton.run(record, spec, gpu_identity=lambda: {"gpu_name": "RTX 4080 SUPER",
                                                                    "compute_capability": "8.9"})
        return record, result

    def test_packs_the_model_directory_as_the_artifact(self):
        record, result = self._run(triton.DEEPSTREAM_TENSORRT)
        self.assertEqual((result["engine_name"], result["max_batch"], result["gpu_name"]),
                         ("eng", 4, "RTX 4080 SUPER"))
        with tarfile.open(record.artifact) as tar:
            names = sorted(tar.getnames())
        self.assertEqual(names, ["eng", "eng/1", "eng/1/model.plan", "eng/config.pbtxt",
                                 "eng/ds_meta.json"])
        self.assertIn("[build] eng: fp16 engine in 1.0 s", "\n".join(record.log))

    def test_bundle_kind_packs_engine_bundle_and_manifest(self):
        tmp, record, _ = self._setup(triton.DEEPSTREAM_TENSORRT)
        pkg = tmp / "app" / "deepstream" / "dsrunner"
        (pkg / "bundle.py").write_text(FAKE_BUNDLE)
        spec = triton.parse_spec({"kind": "triton_bundle", "name": "eng", "max_batch": 4,
                                  "bundle": {"stem": "gun-triton-x", "source": {"a": 1}}})
        with mock.patch.object(triton, "APP_ROOT", tmp / "app"), \
                mock.patch.object(triton, "PARSER_CACHE", tmp / "parsers"), \
                mock.patch.object(triton, "python", return_value=sys.executable):
            result = triton.run(record, spec, gpu_identity=lambda: {"gpu_name": "RTX 4090"})
        self.assertEqual((result["kind"], result["bundle_name"]), ("triton_bundle", "gun-triton-x.tar.gz"))
        with tarfile.open(record.artifact) as tar:
            names = set(tar.getnames())
            manifest = json.load(tar.extractfile("manifest.json"))
        self.assertTrue({"engine/eng/1/model.plan", "engine/eng/ds_meta.json",
                         "bundle/gun-triton-x.tar.gz", "manifest.json"} <= names, names)
        self.assertEqual(manifest["source"], {"a": 1})
        self.assertTrue((tmp / "parsers").is_dir())
        self.assertIn("[bundle] wrote", "\n".join(record.log))

    def test_an_engine_from_another_tensorrt_is_rejected(self):
        with self.assertRaises(RuntimeError):
            self._run("11.1.0.106")


if __name__ == "__main__":
    unittest.main()
