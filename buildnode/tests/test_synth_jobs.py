"""Launching on the generation box, end to end, without a GPU.

The node's /synth/jobs endpoints queue a job into the spool; chk_runner.py runs
the template scripts (chk_generate.py / chk_score.py with CHK_FAKE=1) on it; the
run they deliver must be what Django reads: unscored after generation, scored
after scoring, with the earlier scoring kept.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("BUILDNODE_TOKEN", "unit-test-token")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from buildnode import synth  # noqa: E402

KIT = Path(__file__).resolve().parents[1] / "synth_kit"
sys.path.insert(0, str(KIT))
import chk_runner  # noqa: E402
import chk_synth  # noqa: E402

TOKEN = {"Authorization": "Bearer unit-test-token"}


def _generate_params(folder="11.12.2026_test", n=3):
    return {
        "schema": "chk.synth.job/1", "folder": folder,
        "run": {"title": "Test run", "summary": "s", "scenario": "aimed", "round": 9, "tags": ["t"], "parent": ""},
        "generator": {"model": "fake", "steps": 8, "cfg": 1.0, "width": 256, "height": 144, "seed": 5},
        "prompt": {"template": "a {weapon}", "attributes": {"weapon": ["pistol", "rifle"]}, "mode": "grid"},
        "frames": [{"id": f"f{i:04d}", "prompt": "a pistol", "negative_prompt": "", "seed": 5 + i,
                    "attrs": {"weapon": "pistol"}} for i in range(1, n + 1)],
        "extra": {},
    }


class JobTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.delivery = base / "delivery"
        self.delivery.mkdir()
        self.spool = base / "spool"
        (self.spool / "jobs").mkdir(parents=True)
        self.patches = [mock.patch.object(synth, "SYNTH_DIR", self.delivery),
                        mock.patch.object(synth, "SPOOL_DIR", self.spool)]
        for p in self.patches:
            p.start()
        app = FastAPI()
        app.include_router(synth.router)
        self.client = TestClient(app)
        py = sys.executable
        self.runner = chk_runner.Runner(
            spool=self.spool, delivery=self.delivery, cwd=KIT, poll=0.05, log=lambda m: None,
            commands={"generate": f"{py} chk_generate.py --params {{params}}",
                      "score": f"{py} chk_score.py --params {{params}}",
                      "train": f"{py} chk_train.py --params {{params}}"},
            env={"CHK_FAKE": "1", "PYTHONPATH": str(KIT)})

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def submit(self, job_id, kind, params):
        return self.client.post("/synth/jobs", headers=TOKEN, json={"id": job_id, "kind": kind, "params": params})

    def test_generate_then_score_then_rescore(self):
        r = self.submit("gen-1", "generate", _generate_params())
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["state"], "queued")
        self.assertFalse(r.json()["runner"]["alive"])

        self.runner.loop(once=True)
        job = self.client.get("/synth/jobs/gen-1", headers=TOKEN).json()
        self.assertEqual(job["state"], "done", job.get("log"))
        self.assertEqual(job["progress"]["done"], 3)
        self.assertIn("generating 3 frame(s)", job["log"])
        self.assertTrue(self.client.get("/synth/jobs", headers=TOKEN).json()["runner"]["alive"])

        run_dir = self.delivery / "11.12.2026_test"
        meta = json.loads((run_dir / "run.json").read_text())
        self.assertIs(meta["scored"], False)
        self.assertEqual(meta["title"], "Test run")
        self.assertEqual(meta["dimensions"], ["weapon"])
        self.assertEqual(chk_synth.validate(run_dir), [])

        score = {"schema": "chk.synth.job/1", "folder": "11.12.2026_test",
                 "detector": {"name": "detector_a", "weights": "w.pth", "threshold": 0.35, "classes": ["gun"]},
                 "known_at": 0.85, "band": None, "only": "all", "extra": {}}
        self.assertEqual(self.submit("score-1", "score", score).status_code, 200)
        self.runner.loop(once=True)
        self.assertEqual(self.client.get("/synth/jobs/score-1", headers=TOKEN).json()["state"], "done")
        meta = json.loads((run_dir / "run.json").read_text())
        self.assertIs(meta["scored"], True)
        self.assertEqual(meta["detector"]["name"], "detector_a")
        self.assertEqual(len(meta["scorings"]), 1)

        self.assertEqual(self.submit("score-2", "score", {**score, "detector": {**score["detector"], "name": "detector_b"}}).status_code, 200)
        self.runner.loop(once=True)
        meta = json.loads((run_dir / "run.json").read_text())
        self.assertEqual([s["detector"]["name"] for s in meta["scorings"]], ["detector_a", "detector_b"])
        self.assertEqual(len(list((run_dir / "scorings").iterdir())), 2)
        self.assertEqual(chk_synth.validate(run_dir), [])

    def test_generation_never_writes_over_a_run(self):
        (self.delivery / "taken").mkdir()
        self.assertEqual(self.submit("gen-x", "generate", _generate_params("taken")).status_code, 409)

    def test_scoring_needs_a_run(self):
        r = self.submit("score-x", "score", {"folder": "nothing_here"})
        self.assertEqual(r.status_code, 404)

    def test_bad_ids_and_folders_are_refused(self):
        self.assertEqual(self.submit("../evil", "generate", _generate_params()).status_code, 400)
        self.assertEqual(self.submit("gen-2", "generate", _generate_params("../x")).status_code, 400)
        self.assertEqual(self.submit("gen-3", "bake", _generate_params()).status_code, 400)

    def test_cancel_before_start(self):
        self.submit("gen-c", "generate", _generate_params())
        self.assertTrue(self.client.post("/synth/jobs/gen-c/cancel", headers=TOKEN).json()["cancel_requested"])
        self.runner.loop(once=True)
        self.assertEqual(self.client.get("/synth/jobs/gen-c", headers=TOKEN).json()["state"], "cancelled")
        self.assertFalse((self.delivery / "11.12.2026_test").exists())

    def test_a_failing_script_fails_the_job(self):
        self.runner.commands["generate"] = f"{sys.executable} -c 'import sys; print(\"boom\"); sys.exit(3)'"
        self.submit("gen-f", "generate", _generate_params())
        self.runner.loop(once=True)
        job = self.client.get("/synth/jobs/gen-f", headers=TOKEN).json()
        self.assertEqual(job["state"], "failed")
        self.assertEqual(job["status"]["exit_code"], 3)
        self.assertIn("boom", job["log"])

    def test_a_job_left_running_by_a_dead_runner_is_failed(self):
        self.submit("gen-r", "generate", _generate_params())
        d = self.spool / "jobs" / "gen-r"
        (d / "status.json").write_text(json.dumps({"state": "running", "pid": 999999, "runner_pid": 999998}))
        self.runner.recover()
        self.assertEqual(self.client.get("/synth/jobs/gen-r", headers=TOKEN).json()["state"], "failed")

    def test_without_a_spool_launching_is_off(self):
        with mock.patch.object(synth, "SPOOL_DIR", Path(self.tmp.name) / "none"):
            self.assertEqual(self.submit("gen-n", "generate", _generate_params()).status_code, 404)
            self.assertEqual(synth.describe()["jobs"], {"enabled": False})


if __name__ == "__main__":
    unittest.main()


class TrainTests(unittest.TestCase):
    """LoRA training: data upload first, then the job; the runner hands it to chk_train.py."""

    setUp, tearDown, submit = JobTests.setUp, JobTests.tearDown, JobTests.submit

    def _tar(self, names):
        import io
        import tarfile

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for name, body in names.items():
                info = tarfile.TarInfo(name)
                info.size = len(body)
                tar.addfile(info, io.BytesIO(body))
        return buf.getvalue()

    def _params(self, name="style_a"):
        return {"folder": name, "lora": {"name": name, "trigger": "cctvframe", "caption": "{trigger}", "steps": 20,
                                         "rank": 8, "alpha": 8, "lr": 1e-4, "resolution": 512, "batch": 1,
                                         "base_model": "z", "save_every": 0},
                "dataset": {"name": "ds", "count": 2, "files": ["a.png", "b.png"]}, "captions": {}, "extra": {}}

    def test_train_needs_its_data_first(self):
        self.assertEqual(self.submit("train-1", "train", self._params()).status_code, 409)

    def test_upload_is_flat_only(self):
        body = self._tar({"a.png": b"x", "../evil.txt": b"y", "sub/c.png": b"z", "a.txt": b"cctvframe"})
        r = self.client.put("/synth/data/train-1", headers=TOKEN, content=body)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(sorted(p.name for p in (self.spool / "data" / "train-1").iterdir()), ["a.png", "a.txt"])
        self.assertFalse((self.spool / "evil.txt").exists())
        self.assertEqual(self.client.put("/synth/data/train-1", headers=TOKEN, content=body).status_code, 409)

    def test_train_end_to_end(self):
        loras = Path(self.tmp.name) / "loras"
        self.runner.env["CHK_LORA_DIR"] = str(loras)
        body = self._tar({"a.png": b"x", "a.txt": b"cctvframe", "b.png": b"y", "b.txt": b"cctvframe"})
        self.assertEqual(self.client.put("/synth/data/train-1", headers=TOKEN, content=body).status_code, 200)
        self.assertEqual(self.submit("train-1", "train", self._params()).status_code, 200)
        self.runner.loop(once=True)
        st = self.client.get("/synth/jobs/train-1", headers=TOKEN).json()
        self.assertEqual(st["state"], "done", st.get("log"))
        self.assertEqual(st["result"]["file"], "style_a.safetensors")
        self.assertEqual(st["result"]["images"], 2)
        self.assertTrue((loras / "style_a.safetensors").is_file())
        self.assertEqual(list(self.delivery.iterdir()), [])  # nothing lands in the delivery folder

    def test_train_refuses_an_existing_lora(self):
        loras = Path(self.tmp.name) / "loras"
        loras.mkdir()
        (loras / "style_a.safetensors").write_bytes(b"old")
        self.runner.env["CHK_LORA_DIR"] = str(loras)
        self.client.put("/synth/data/train-1", headers=TOKEN, content=self._tar({"a.png": b"x"}))
        self.submit("train-1", "train", self._params())
        self.runner.loop(once=True)
        self.assertEqual(self.client.get("/synth/jobs/train-1", headers=TOKEN).json()["state"], "failed")
        self.assertEqual((loras / "style_a.safetensors").read_bytes(), b"old")
