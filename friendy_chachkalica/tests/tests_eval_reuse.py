"""A re-run eval predicts only the images its earlier predictions do not cover.

See :mod:`friendy_chachkalica.ml.eval_reuse`. Pinned here: which predictions are
trusted (key match, the legacy result check, an opt-out), the set-aside file
dance that survives a crash, and that ``predict_dataset`` runs the model on the
new images only while every image still ends up in the records it scores.
"""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import torch
import yaml

from friendy_chachkalica.ml import eval_checkpoint as eval_checkpoint_mod
from friendy_chachkalica.ml import eval_reuse
from friendy_chachkalica.ml import train as train_mod


def _record(name, score=0.9, size=(10, 10)):
    return {"image_path": f"/data/images/{name}", "label_path": None,
            "orig_size": torch.tensor(size), "views": None,
            "predictions": torch.tensor([[1.0, 1.0, 5.0, 5.0, score, 0.0]])}


class ReuseTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "eval-1"
        self.out.mkdir()
        self.ckpt = Path(self.tmp.name) / "model.pt"
        self.ckpt.write_bytes(b"weights")
        self.request = {"checkpoint_path": str(self.ckpt), "images": "/data/images",
                        "classes": ["gun"], "output_dir": str(self.out),
                        "score_threshold": 0.25, "map_score_threshold": 0.001}

    def _save_run(self, names, *, keyed=True):
        torch.save([_record(n) for n in names], self.out / eval_reuse.PREDICTIONS)
        if keyed:
            eval_reuse.finish(self.out, self.request)


class PrepareTests(ReuseTestBase):
    def test_keyed_predictions_are_set_aside_and_returned(self):
        self._save_run(["a.jpg", "b.jpg"])
        reuse = eval_reuse.prepare(self.out, self.request)
        self.assertEqual(sorted(reuse), ["a.jpg", "b.jpg"])
        self.assertFalse((self.out / eval_reuse.PREDICTIONS).exists())
        self.assertTrue((self.out / eval_reuse.PRIOR).exists())

    def test_a_changed_threshold_means_a_full_run(self):
        self._save_run(["a.jpg"])
        self.assertIsNone(eval_reuse.prepare(self.out, {**self.request, "score_threshold": 0.5}))
        self.assertTrue((self.out / eval_reuse.PREDICTIONS).exists())

    def test_a_retrained_checkpoint_means_a_full_run(self):
        self._save_run(["a.jpg"])
        self.ckpt.write_bytes(b"different weights")
        self.assertIsNone(eval_reuse.prepare(self.out, self.request))

    def test_opt_out(self):
        self._save_run(["a.jpg"])
        self.assertIsNone(eval_reuse.prepare(self.out, {**self.request, "reuse_predictions": False}))

    def test_a_crashed_rerun_finds_the_set_aside_file(self):
        self._save_run(["a.jpg"])
        eval_reuse.prepare(self.out, self.request)
        # The run died: no new eval_predictions.pt, the prior one is still there.
        reuse = eval_reuse.prepare(self.out, self.request)
        self.assertEqual(list(reuse), ["a.jpg"])

    def test_finish_keys_new_predictions_and_drops_prior(self):
        self._save_run(["a.jpg"])
        eval_reuse.prepare(self.out, self.request)
        torch.save([_record("a.jpg")], self.out / eval_reuse.PREDICTIONS)
        eval_reuse.finish(self.out, self.request)
        self.assertFalse((self.out / eval_reuse.PRIOR).exists())
        self.assertEqual(json.loads((self.out / eval_reuse.KEY).read_text()),
                         json.loads(json.dumps(eval_reuse.prediction_key(self.request))))


class LegacyTests(ReuseTestBase):
    """Runs from before the key file: trusted only when nothing changed since."""

    def _legacy(self, checkpoint):
        self._save_run(["a.jpg"], keyed=False)
        (self.out / "eval_result.yaml").write_text(yaml.safe_dump({"checkpoint": checkpoint}))

    def test_same_checkpoint_untouched_since_is_trusted(self):
        past = time.time() - 100
        os.utime(self.ckpt, (past, past))
        self._legacy(str(self.ckpt))
        self.assertEqual(list(eval_reuse.prepare(self.out, self.request)), ["a.jpg"])

    def test_checkpoint_newer_than_the_result_is_not(self):
        self._legacy(str(self.ckpt))
        future = time.time() + 100
        os.utime(self.ckpt, (future, future))
        self.assertIsNone(eval_reuse.prepare(self.out, self.request))

    def test_other_checkpoint_is_not(self):
        self._legacy("/elsewhere/model.pt")
        self.assertIsNone(eval_reuse.prepare(self.out, self.request))


class LookupTests(unittest.TestCase):
    def test_matches_by_filename_and_size(self):
        reuse = {"a.jpg": _record("a.jpg")}
        hit = eval_reuse.lookup(reuse, {"image_path": "/other/root/a.jpg",
                                        "orig_size": torch.tensor([10, 10])})
        self.assertIsNotNone(hit)

    def test_a_resized_image_is_predicted_again(self):
        reuse = {"a.jpg": _record("a.jpg")}
        self.assertIsNone(eval_reuse.lookup(reuse, {"image_path": "/data/images/a.jpg",
                                                    "orig_size": torch.tensor([20, 10])}))


class PredictDatasetReuseTests(ReuseTestBase):
    def _batch(self, names):
        images = [torch.zeros(3, 10, 10) for _ in names]
        targets = [{"image_path": f"/data/images/{n}", "label_path": None,
                    "orig_size": torch.tensor([10, 10]),
                    "boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}
                   for n in names]
        return images, targets

    def test_only_new_images_reach_the_model(self):
        seen = []

        def fake_predict(adapter, images, config, pipeline=None, targets=None):
            seen.extend(Path(t["image_path"]).name for t in targets)
            return [torch.tensor([[2.0, 2.0, 6.0, 6.0, 0.5, 0.0]]) for _ in images]

        loader = [self._batch(["a.jpg", "new1.jpg"]), self._batch(["b.jpg"]),
                  self._batch(["new2.jpg"])]
        reuse = {"a.jpg": _record("a.jpg", 0.9), "b.jpg": _record("b.jpg", 0.8)}
        adapter = mock.Mock()
        out = self.out / "eval_predictions.pt"
        with mock.patch.object(train_mod, "_predict_with_config", side_effect=fake_predict), \
             mock.patch.object(train_mod, "_apply_eval_nms", side_effect=lambda p, c: p), \
             mock.patch.object(train_mod, "ScaleCache"), \
             mock.patch.object(train_mod, "full_frame_view", return_value=None):
            result = train_mod.predict_dataset(adapter, loader, torch.device("cpu"), out,
                                               compute_metrics=False, reuse=reuse)

        self.assertEqual(seen, ["new1.jpg", "new2.jpg"])
        self.assertEqual(result["reused_images"], 2)
        self.assertEqual(result["predicted_images"], 2)
        records = {Path(r["image_path"]).name: r for r in torch.load(out, weights_only=False)}
        self.assertEqual(sorted(records), ["a.jpg", "b.jpg", "new1.jpg", "new2.jpg"])
        self.assertAlmostEqual(float(records["a.jpg"]["predictions"][0, 4]), 0.9)
        self.assertAlmostEqual(float(records["new1.jpg"]["predictions"][0, 4]), 0.5)


class RequestWiringTests(ReuseTestBase):
    def _request_file(self, body):
        path = Path(self.tmp.name) / "req.yaml"
        path.write_text(yaml.safe_dump(body))
        return str(path)

    def test_request_passes_reuse_and_keys_the_result(self):
        self._save_run(["a.jpg"])

        def fake_eval(**kwargs):
            torch.save([_record("a.jpg")], self.out / eval_reuse.PREDICTIONS)
            return {"metrics": {}}

        with mock.patch.object(eval_checkpoint_mod, "eval_checkpoint", side_effect=fake_eval) as run:
            eval_checkpoint_mod.eval_from_request(self._request_file(self.request))
        self.assertEqual(list(run.call_args.kwargs["reuse"]), ["a.jpg"])
        self.assertFalse((self.out / eval_reuse.PRIOR).exists())
        self.assertTrue((self.out / eval_reuse.KEY).exists())


if __name__ == "__main__":
    unittest.main()
