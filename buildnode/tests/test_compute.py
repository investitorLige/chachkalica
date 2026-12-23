"""The full node's file sync and trainer proxy (buildnode/compute.py). No GPU needed."""

import io
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("BUILDNODE_TOKEN", "unit-test-token")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from buildnode import compute, settings  # noqa: E402

TOKEN = {"Authorization": "Bearer unit-test-token"}


def _tar(entries):
    """entries: {abs path: bytes | ("link", target)}"""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as tar:
        for path, data in entries.items():
            info = tarfile.TarInfo(path.lstrip("/"))
            if isinstance(data, tuple):
                info.type = tarfile.SYMTYPE
                info.linkname = data[1]
                tar.addfile(info)
            else:
                info.size = len(data)
                info.mtime = 1_700_000_000
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class ComputeSyncTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = self.tmp.name
        self.data = os.path.join(base, "data")
        self.models = os.path.join(base, "models")
        os.makedirs(self.data)
        os.makedirs(self.models)
        self.patches = [
            mock.patch.object(compute, "ROOTS", (self.data, self.models)),
            mock.patch.object(settings, "WORK_DIR", Path(base) / "work"),
        ]
        for p in self.patches:
            p.start()
        app = FastAPI()
        app.include_router(compute.router)
        self.client = TestClient(app)

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def upload(self, entries):
        return self.client.post("/compute/upload", content=_tar(entries),
                                headers={**TOKEN, "Content-Type": "application/x-tar"})

    def test_everything_needs_the_token(self):
        self.assertEqual(self.client.post("/compute/manifest", json={"roots": []}).status_code, 401)

    def test_upload_then_manifest_round_trips_size_and_mtime(self):
        ds = self.data + "/source/ds"
        resp = self.upload({ds + "/images/a.jpg": b"abc", ds + "/labels/a.txt": b"0 1 2 3 4"})
        self.assertEqual(resp.status_code, 200, resp.text)
        body = self.client.post("/compute/manifest", json={"roots": [ds]}, headers=TOKEN).json()
        self.assertEqual(body["files"][ds + "/images/a.jpg"], [3, 1_700_000_000])
        self.assertEqual(len(body["files"]), 2)

    def test_hf_style_relative_links_are_kept(self):
        repo = self.data + "/hf_cache/hub/models--a--b"
        resp = self.upload({
            repo + "/blobs/abc": b"weights",
            repo + "/snapshots/1/model.safetensors": ("link", "../../blobs/abc"),
        })
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(Path(repo + "/snapshots/1/model.safetensors").read_bytes(), b"weights")
        body = self.client.post("/compute/manifest", json={"roots": [repo]}, headers=TOKEN).json()
        self.assertEqual(body["links"], {repo + "/snapshots/1/model.safetensors": "../../blobs/abc"})

    def test_paths_outside_the_roots_are_refused(self):
        outside = os.path.join(self.tmp.name, "elsewhere", "x")
        self.assertEqual(self.upload({outside: b"no"}).status_code, 400)
        self.assertFalse(os.path.exists(outside))
        self.assertEqual(self.upload({self.data + "/../escape": b"no"}).status_code, 400)

    def test_links_escaping_their_root_are_refused(self):
        resp = self.upload({self.data + "/x/link": ("link", "../../../etc/passwd")})
        self.assertEqual(resp.status_code, 400)
        resp = self.upload({self.data + "/x/abs": ("link", "/etc/passwd")})
        self.assertEqual(resp.status_code, 400)

    def test_excluded_suffixes_and_delete(self):
        d = self.data + "/m"
        self.upload({d + "/a.onnx": b"1", d + "/a.engine": b"2"})
        body = self.client.post("/compute/manifest",
                                json={"roots": [d], "exclude_suffixes": [".engine"]},
                                headers=TOKEN).json()
        self.assertEqual(list(body["files"]), [d + "/a.onnx"])
        resp = self.client.post("/compute/delete", json={"paths": [d + "/a.onnx"]}, headers=TOKEN)
        self.assertEqual(resp.json()["removed"], 1)
        self.assertFalse(os.path.exists(d + "/a.onnx"))

    def test_archive_returns_the_named_files(self):
        out = self.data + "/training/runs/r-1"
        self.upload({out + "/best.pt": b"model", out + "/log.txt": b"log"})
        resp = self.client.post("/compute/archive", json={"paths": [out + "/best.pt"]},
                                headers=TOKEN)
        self.assertEqual(resp.status_code, 200)
        with tarfile.open(fileobj=io.BytesIO(resp.content)) as tar:
            self.assertEqual(tar.getnames(), [(out + "/best.pt").lstrip("/")])

    def test_release_removes_one_job_but_never_a_category(self):
        out = self.data + "/training/runs/r-2"
        self.upload({out + "/best.pt": b"model"})
        self.assertEqual(self.client.post("/compute/release", json={"path": out},
                                          headers=TOKEN).json(), {"removed": True})
        self.assertFalse(os.path.exists(out))
        self.upload({self.data + "/source/ds/a.jpg": b"x"})
        resp = self.client.post("/compute/release", json={"path": self.data + "/source"},
                                headers=TOKEN)
        self.assertEqual(resp.status_code, 400)
        resp = self.client.post("/compute/release", json={"path": self.data}, headers=TOKEN)
        self.assertEqual(resp.status_code, 400)

    def test_clear_is_refused_while_a_job_runs(self):
        self.upload({self.data + "/source/ds/a.jpg": b"x"})
        with mock.patch.object(compute, "trainer_active", return_value=1):
            self.assertEqual(self.client.post("/compute/clear", headers=TOKEN).status_code, 409)
        with mock.patch.object(compute, "trainer_active", return_value=0):
            self.assertEqual(self.client.post("/compute/clear", headers=TOKEN).status_code, 200)
        self.assertEqual(os.listdir(self.data), [])

    def test_proxy_forwards_only_the_job_api(self):
        self.assertEqual(self.client.get("/fc/predict_image", headers=TOKEN).status_code, 404)
        self.assertEqual(self.client.post("/fc/promote_labels", headers=TOKEN).status_code, 404)

    def test_proxy_refuses_a_launch_while_an_engine_builds(self):
        from buildnode import builds

        with mock.patch.object(builds, "stats", return_value={"busy": True}):
            resp = self.client.post("/fc/train", json={}, headers=TOKEN)
        self.assertEqual(resp.status_code, 409)

    def test_vlm_infer_writes_the_frame_and_passes_its_path_to_the_vlm(self):
        import json

        seen = {}

        class FakeClient:
            def __init__(self, *a, **k):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, url, json=None):
                seen["url"], seen["body"] = url, json
                seen["bytes"] = Path(json["image_path"]).read_bytes()
                return mock.Mock(content=b'{"text": "gun"}', status_code=200,
                                 headers={"content-type": "application/json"})

        frames = os.path.join(self.data, "vlm_frames")
        with mock.patch.object(compute, "VLM_FRAMES", frames), \
                mock.patch.object(compute.httpx, "AsyncClient", FakeClient):
            resp = self.client.post(
                "/vlm/infer", headers=TOKEN,
                files={"image": ("f.jpg", b"jpegbytes", "image/jpeg")},
                data={"payload": json.dumps({"prompt": "p", "weights": "org/m"})})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"text": "gun"})
        self.assertTrue(seen["url"].endswith("/infer"))
        self.assertEqual(seen["body"]["prompt"], "p")
        self.assertEqual(seen["bytes"], b"jpegbytes")
        self.assertEqual(os.listdir(frames), [])  # the frame does not outlive the call

    def test_vlm_infer_is_refused_while_an_engine_builds(self):
        from buildnode import builds

        with mock.patch.object(builds, "stats", return_value={"busy": True}):
            resp = self.client.post("/vlm/infer", headers=TOKEN,
                                    files={"image": ("f.jpg", b"x", "image/jpeg")})
        self.assertEqual(resp.status_code, 409)


if __name__ == "__main__":
    unittest.main()


class DeepStreamProxyTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(compute.router)
        self.client = TestClient(app)

    def test_no_runner_installed_is_a_clear_404(self):
        with mock.patch.object(compute, "DS_URL", ""):
            resp = self.client.get("/ds/health", headers=TOKEN)
        self.assertEqual(resp.status_code, 404)
        self.assertIn("no DeepStream runner", resp.text)
        self.assertEqual(compute.ds_health(), {"reachable": False, "installed": False})

    def test_only_the_eval_api_is_forwarded(self):
        with mock.patch.object(compute, "DS_URL", "http://127.0.0.1:8210"):
            resp = self.client.post("/ds/bundles/build", json={}, headers=TOKEN)
        self.assertEqual(resp.status_code, 404)

    def test_a_launch_waits_for_the_trainer(self):
        with mock.patch.object(compute, "DS_URL", "http://127.0.0.1:8210"), \
                mock.patch.object(compute, "trainer_active", return_value=1):
            resp = self.client.post("/ds/video_evals", json={}, headers=TOKEN)
        self.assertEqual(resp.status_code, 409)

    def test_the_trainer_waits_for_a_deepstream_eval(self):
        with mock.patch.object(compute, "ds_running", return_value="run35"):
            resp = self.client.post("/fc/video_eval", json={}, headers=TOKEN)
        self.assertEqual(resp.status_code, 409)
        self.assertIn("run35", resp.text)

    def test_calls_are_forwarded_with_their_body(self):
        seen = {}

        class FakeClient:
            def __init__(self, timeout):
                seen["timeout"] = timeout

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def request(self, method, url, params=None, content=None, headers=None):
                seen.update(method=method, url=url, content=content)
                return mock.Mock(content=b'{"status": "running"}', status_code=202,
                                 headers={"content-type": "application/json"})

        with mock.patch.object(compute, "DS_URL", "http://127.0.0.1:8210"), \
                mock.patch.object(compute, "trainer_active", return_value=0), \
                mock.patch.object(compute.httpx, "AsyncClient", FakeClient):
            resp = self.client.post("/ds/models/build", json={"name": "m"}, headers=TOKEN)
        self.assertEqual(resp.status_code, 202)
        self.assertEqual(seen["url"], "http://127.0.0.1:8210/models/build")
        self.assertEqual(seen["timeout"], compute.DS_BUILD_TIMEOUT)
        self.assertIn(b'"m"', seen["content"])
