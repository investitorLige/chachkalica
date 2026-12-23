"""The node's read-only synthetic-run endpoints (buildnode/synth.py). No GPU needed."""

import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("BUILDNODE_TOKEN", "unit-test-token")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from buildnode import synth  # noqa: E402

TOKEN = {"Authorization": "Bearer unit-test-token"}
PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
       b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82")


class SynthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name) / "delivery"
        run = root / "07.12.2026_aimed_100"
        (run / "images").mkdir(parents=True)
        (run / "images" / "up_001.png").write_bytes(PNG)
        (run / "images" / "up_002.png").write_bytes(PNG)
        (run / "run.json").write_text(json.dumps({"title": "One hundred aimed frames"}))
        (run / "frames.jsonl").write_text('{"file": "images/up_001.png"}\n')
        (root / "not_ready" / "images").mkdir(parents=True)
        (Path(self.tmp.name) / "secret.txt").write_text("nope")
        self.patches = [
            mock.patch.object(synth, "SYNTH_DIR", root),
            mock.patch.object(synth, "THUMB_DIR", Path(self.tmp.name) / "thumbs"),
        ]
        for p in self.patches:
            p.start()
        app = FastAPI()
        app.include_router(synth.router)
        self.client = TestClient(app)

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_needs_the_token(self):
        self.assertEqual(self.client.get("/synth/runs").status_code, 401)

    def test_lists_runs_with_and_without_manifest(self):
        body = self.client.get("/synth/runs", headers=TOKEN).json()
        runs = {r["id"]: r for r in body["runs"]}
        self.assertTrue(runs["07.12.2026_aimed_100"]["has_manifest"])
        self.assertEqual(runs["07.12.2026_aimed_100"]["images"], 2)
        self.assertEqual(runs["07.12.2026_aimed_100"]["title"], "One hundred aimed frames")
        self.assertFalse(runs["not_ready"]["has_manifest"])
        self.assertEqual(runs["not_ready"]["missing"], ["run.json", "frames.jsonl"])

    def test_digest_moves_when_the_manifest_changes(self):
        before = self.client.get("/synth/runs/07.12.2026_aimed_100", headers=TOKEN).json()["digest"]
        frames = synth.SYNTH_DIR / "07.12.2026_aimed_100" / "frames.jsonl"
        frames.write_text(frames.read_text() + '{"file": "images/up_002.png"}\n')
        after = self.client.get("/synth/runs/07.12.2026_aimed_100", headers=TOKEN).json()
        self.assertNotEqual(before, after["digest"])
        self.assertEqual(len(after["frames"].splitlines()), 2)

    def test_run_without_manifest_is_409(self):
        self.assertEqual(self.client.get("/synth/runs/not_ready", headers=TOKEN).status_code, 409)

    def test_files_cannot_leave_the_run(self):
        for bad in ("/synth/runs/07.12.2026_aimed_100/file/../../secret.txt",
                    "/synth/runs/07.12.2026_aimed_100/file/%2E%2E/%2E%2E/secret.txt",
                    "/synth/runs/..%2Fsecret.txt"):
            r = self.client.get(bad, headers=TOKEN)
            self.assertIn(r.status_code, (400, 404), bad)
            self.assertNotIn(b"nope", r.content)

    def test_serves_a_file(self):
        r = self.client.get("/synth/runs/07.12.2026_aimed_100/file/images/up_001.png", headers=TOKEN)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.content, PNG)

    def test_thumbnail_or_original_without_pillow(self):
        r = self.client.get("/synth/runs/07.12.2026_aimed_100/file/images/up_001.png?thumb=300", headers=TOKEN)
        self.assertEqual(r.status_code, 200)
        try:
            import PIL  # noqa: F401
            self.assertEqual(r.headers["content-type"], "image/jpeg")
        except ImportError:
            self.assertEqual(r.content, PNG)

    def test_archive(self):
        r = self.client.post("/synth/runs/07.12.2026_aimed_100/archive", headers=TOKEN,
                             json={"files": ["images/up_001.png", "images/up_002.png"]})
        self.assertEqual(r.status_code, 200)
        with tarfile.open(fileobj=io.BytesIO(r.content)) as tar:
            self.assertEqual(sorted(tar.getnames()), ["images/up_001.png", "images/up_002.png"])

    def test_archive_refuses_missing_and_outside_files(self):
        r = self.client.post("/synth/runs/07.12.2026_aimed_100/archive", headers=TOKEN,
                             json={"files": ["images/nope.png"]})
        self.assertEqual(r.status_code, 404)
        r = self.client.post("/synth/runs/07.12.2026_aimed_100/archive", headers=TOKEN,
                             json={"files": ["../../secret.txt"]})
        self.assertEqual(r.status_code, 400)

    def test_disabled_without_the_mount(self):
        with mock.patch.object(synth, "SYNTH_DIR", Path(self.tmp.name) / "absent"):
            self.assertEqual(synth.describe(), {"enabled": False})
            self.assertEqual(self.client.get("/synth/runs", headers=TOKEN).status_code, 404)


class KitTests(unittest.TestCase):
    def test_writer_and_validate(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "synth_kit"))
        try:
            import chk_synth
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "r1"
            (run / "images").mkdir(parents=True)
            (run / "images" / "a.png").write_bytes(PNG)
            with chk_synth.RunWriter(run, title="t", detector={"threshold": 0.35}) as w:
                w.frame(file="images/a.png", attrs={"aim": "raised"},
                        detections=[{"cls": "gun", "conf": 0.5, "box": [1, 2, 30, 40]}])
                with self.assertRaises(ValueError):
                    w.frame(file="images/a.png")  # same id twice
                w.frame(file="images/missing.png", failed=True)
            self.assertEqual(chk_synth.validate(run), [])
            meta = json.loads((run / "run.json").read_text())
            self.assertEqual(meta["timing"]["failures"], 1)
            with self.assertRaises(ValueError):
                with chk_synth.RunWriter(Path(tmp) / "r2", title="t") as w2:
                    (Path(tmp) / "r2" / "b.png").write_bytes(PNG)
                    w2.frame(file="b.png", detections=[{"cls": "gun", "conf": 1, "box": [10, 10, 5, 50]}])
            self.assertFalse((Path(tmp) / "r2" / "run.json").exists())


if __name__ == "__main__":
    unittest.main()
