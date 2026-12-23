"""Surviving a machine reset: atomic checkpoints, a resumable shuffle order, and
mid-epoch checkpoints that lose no sample and repeat none."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, Dataset

from friendy_chachkalica.data import ResumableSampler
from friendy_chachkalica.ml import train as train_mod


class ResumableSamplerTests(unittest.TestCase):
    def test_the_order_is_a_function_of_seed_and_epoch(self):
        a, b = ResumableSampler(50, seed=7), ResumableSampler(50, seed=7)
        a.set_epoch(3)
        b.set_epoch(3)
        self.assertEqual(list(a), list(b))
        b.set_epoch(4)
        self.assertNotEqual(list(a), list(b))
        self.assertEqual(sorted(a), list(range(50)))

    def test_a_resume_skips_exactly_what_was_trained(self):
        full = ResumableSampler(37, seed=1)
        full.set_epoch(2)
        order = list(full)
        resumed = ResumableSampler(37, seed=1)
        resumed.set_epoch(2, start=12)
        self.assertEqual(list(resumed), order[12:])
        self.assertEqual(len(resumed), 25)

    def test_the_remainder_shards_across_any_number_of_gpus(self):
        order = ResumableSampler(41, seed=5)
        order.set_epoch(1, start=9)
        remainder = list(order)  # 32 samples
        for world in (2, 3, 5):
            shards = []
            for rank in range(world):
                shard = ResumableSampler(41, seed=5, rank=rank, world=world)
                shard.set_epoch(1, start=9)
                self.assertEqual(len(shard), len(list(shard)))
                self.assertEqual(len(shard), len(remainder) // world)  # equal on every rank
                shards.extend(shard)
            usable = len(remainder) - len(remainder) % world
            # None repeated; only the remainder's last < world are left out.
            self.assertEqual(sorted(shards), sorted(remainder[:usable]))

    def test_k_batches_per_rank_cover_the_first_k_times_batch_times_world(self):
        world, batch = 3, 4
        full = ResumableSampler(50, seed=2)
        full.set_epoch(1)
        covered = []
        for rank in range(world):
            shard = ResumableSampler(50, seed=2, rank=rank, world=world)
            shard.set_epoch(1)
            covered.extend(list(shard)[: 2 * batch])  # 2 batches each
        self.assertEqual(sorted(covered), sorted(full.order()[: 2 * batch * world]))


class AtomicCheckpointTests(unittest.TestCase):
    def test_save_keeps_the_previous_and_leaves_no_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            last = Path(tmp) / "last.pt"
            train_mod.save_checkpoint({"epoch": 1}, last, keep_previous=True)
            train_mod.save_checkpoint({"epoch": 2}, last, keep_previous=True)
            self.assertEqual(torch.load(last)["epoch"], 2)
            self.assertEqual(torch.load(Path(tmp) / "last.prev.pt")["epoch"], 1)
            self.assertFalse((Path(tmp) / "last.pt.partial").exists())

    def test_a_truncated_last_falls_back_to_the_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            train_mod.save_checkpoint({"epoch": 4}, run_dir / "last.pt", keep_previous=True)
            train_mod.save_checkpoint({"epoch": 5}, run_dir / "last.pt", keep_previous=True)
            data = (run_dir / "last.pt").read_bytes()
            (run_dir / "last.pt").write_bytes(data[: len(data) // 2])  # a reset mid-write
            path, state = train_mod._load_resume_checkpoint(run_dir, torch.device("cpu"))
            self.assertEqual(path.name, "last.prev.pt")
            self.assertEqual(state["epoch"], 4)

    def test_a_missing_last_falls_back_too_and_nothing_is_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            self.assertEqual(train_mod._load_resume_checkpoint(run_dir, torch.device("cpu")),
                             (None, None))
            train_mod.save_checkpoint({"epoch": 1}, run_dir / "last.prev.pt")
            path, state = train_mod._load_resume_checkpoint(run_dir, torch.device("cpu"))
            self.assertEqual((path.name, state["epoch"]), ("last.prev.pt", 1))

    def test_yaml_writes_are_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.yaml"
            train_mod._write_yaml(path, [{"epoch": 1}])
            self.assertTrue(path.exists())
            self.assertFalse((Path(tmp) / "history.yaml.partial").exists())


class _Points(Dataset):
    """Sample i is a 1-pixel "image" holding i, so the trained-on set is visible."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return torch.full((1, 1, 1), float(index)), {"boxes": torch.zeros((0, 4)),
                                                     "labels": torch.zeros((0,), dtype=torch.long)}


def _collate(batch):
    return [b[0] for b in batch], [b[1] for b in batch]


class _Adapter:
    """A tiny trainable model that records every sample it trains on."""

    supports_amp = False

    def __init__(self):
        self.model = torch.nn.Linear(1, 1)
        self.seen = []

    def train(self):
        self.model.train()

    def training_step(self, images, targets):
        x = torch.stack([image.reshape(1) for image in images])
        self.seen.extend(int(v) for v in x.reshape(-1).tolist())
        loss = (self.model(x) ** 2).mean()
        return loss, {"l2": loss.detach()}


def _config(batch_size):
    return SimpleNamespace(
        pipeline=None,
        training=SimpleNamespace(warmup_steps=0, batch_size=batch_size,
                                 gradient_clip_norm=None, amp=False),
    )


class MidEpochResumeTests(unittest.TestCase):
    def tearDown(self):
        train_mod._STOP.clear()

    def _loader(self, n, batch_size, seed, epoch, start=0):
        sampler = ResumableSampler(n, seed=seed)
        sampler.set_epoch(epoch, start=start)
        return DataLoader(_Points(n), batch_size=batch_size, sampler=sampler,
                          collate_fn=_collate), sampler

    def test_a_stop_checkpoints_and_the_resume_finishes_the_epoch(self):
        n, bs = 11, 2
        adapter = _Adapter()
        optimizer = torch.optim.SGD(adapter.model.parameters(), lr=0.01)
        checkpoints = []

        def on_checkpoint(done, sums):
            checkpoints.append((done, dict(sums)))
            if len(checkpoints) == 2:
                train_mod._STOP.set()  # SIGTERM arrives mid-epoch

        loader, sampler = self._loader(n, bs, seed=3, epoch=1)
        with self.assertRaises(train_mod.TrainingStopped):
            train_mod.train_one_epoch(adapter, loader, optimizer, None, _config(bs),
                                      torch.device("cpu"), checkpoint_every_s=1e-9,
                                      on_checkpoint=on_checkpoint)
        done, sums = checkpoints[-1]
        first_part = list(adapter.seen)
        self.assertEqual(len(first_part), done * bs)
        self.assertEqual(first_part, sampler.order()[: done * bs])

        # The run resumes (maybe on another machine): same seed, same epoch.
        train_mod._STOP.clear()
        adapter.seen.clear()
        loader, _ = self._loader(n, bs, seed=3, epoch=1, start=done * bs)
        summary = train_mod.train_one_epoch(
            adapter, loader, optimizer, None, _config(bs), torch.device("cpu"),
            resume_from={"epoch": 1, "batches_done": done, "samples_done": done * bs,
                         "sums": sums, "rng": None})
        self.assertEqual(sorted(first_part + adapter.seen), list(range(n)))
        self.assertEqual(summary["num_images"], n)  # the epoch's stats span both halves

    def test_without_checkpoints_nothing_changes(self):
        adapter = _Adapter()
        optimizer = torch.optim.SGD(adapter.model.parameters(), lr=0.01)
        loader = DataLoader(_Points(6), batch_size=2, shuffle=True, collate_fn=_collate)
        summary = train_mod.train_one_epoch(adapter, loader, optimizer, None, _config(2),
                                            torch.device("cpu"))
        self.assertEqual(summary["num_images"], 6)
        self.assertEqual(sorted(adapter.seen), list(range(6)))


if __name__ == "__main__":
    unittest.main()
