"""Multi-GPU (DDP) training, exercised for real with gloo on CPU: two processes
per group, spawned like torchrun would.

* the window logic: one optimizer step per ``accumulate_steps`` batches, the
  allreduce only on each window's last backward, the step's gradient the mean
  over every chunk of every rank (checked against a hand-computed reference);
* a rank whose window ends with nothing to train on still joins the allreduce;
* rank 0 alone validates and writes the run's files, its decisions (early stop,
  best) reach every rank, the epoch's stats cover every rank;
* a mid-epoch stop on one rank checkpoints on all of them, and the run resumes
  on a different number of GPUs without losing or repeating a sample.
"""

import os
import signal
import socket
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.multiprocessing as mp
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from friendy_chachkalica.config import DDPConfig, load_config
from friendy_chachkalica.data import ResumableSampler
from friendy_chachkalica.ml import distributed
from friendy_chachkalica.ml import train as train_mod
from friendy_chachkalica.ml.adapters.train_forward import TrainForwardMixin

# A hung group fails the test instead of hanging the suite.
os.environ.setdefault("FC_DDP_TIMEOUT_MIN", "2")
os.environ.setdefault("FC_DDP_WAIT_TIMEOUT_MIN", "2")


# ── spawning a group ─────────────────────────────────────────────────────────


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _entry(rank, fn, world, port, args):
    os.environ.update({
        "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "RANK": str(rank),
        "WORLD_SIZE": str(world), "LOCAL_RANK": str(rank), "FC_DDP_BACKEND": "gloo",
        "CUDA_VISIBLE_DEVICES": "",
    })
    try:
        fn(rank, *args)
    finally:
        distributed.cleanup()


def _run_group(fn, world, *args, timeout=240):
    context = mp.start_processes(_entry, args=(fn, world, _free_port(), args), nprocs=world,
                                 join=False, start_method="spawn")
    deadline = time.monotonic() + timeout
    while not context.join(timeout=1):
        if time.monotonic() > deadline:
            for process in context.processes:
                process.kill()
            raise AssertionError(f"DDP group of {world} did not finish in {timeout}s (hung?)")


# ── the window logic, against a reference ────────────────────────────────────


class _Points(Dataset):
    """Sample i is a 1-pixel "image" holding i."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return torch.full((1, 1, 1), float(index)), {
            "boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)}


def _collate(batch):
    return [b[0] for b in batch], [b[1] for b in batch]


def _toy_linear():
    model = torch.nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(0.3)
        model.bias.fill_(-0.2)
    return model


def _toy_loss(model, values):
    x = torch.tensor(values, dtype=torch.float32).reshape(-1, 1) / 10.0
    return model(x).pow(2).mean()


class _ToyAdapter(TrainForwardMixin):
    supports_amp = False

    def __init__(self):
        self.model = _toy_linear()
        self.seen = []

    def train(self, mode=True):
        self.model.train(mode)

    def training_step(self, images, targets):
        values = [float(image.reshape(-1)[0]) for image in images]
        self.seen.extend(int(v) for v in values)
        x = torch.tensor(values, dtype=torch.float32).reshape(-1, 1) / 10.0
        loss = self._train_forward(x).pow(2).mean()
        return loss, {"l2": loss.detach()}


def _toy_config(batch_size):
    return SimpleNamespace(
        pipeline=None,
        training=SimpleNamespace(warmup_steps=0, batch_size=batch_size,
                                 gradient_clip_norm=None, amp=False),
    )


def _reference(n, batch_size, accumulate, world, seed, lr, dropped=frozenset()):
    """What the group must compute: per window, one SGD step on the mean of the
    chunk gradients over every rank's batches in it (dropped batches are empty)."""
    model = _toy_linear()
    batches = []
    for rank in range(world):
        sampler = ResumableSampler(n, seed=seed, rank=rank, world=world)
        sampler.set_epoch(1)
        order = list(sampler)
        batches.append([order[i:i + batch_size] for i in range(0, len(order), batch_size)])
    count_batches = len(batches[0])
    steps = 0
    for first in range(0, count_batches, accumulate):
        total, chunks = None, 0
        for rank in range(world):
            for index in range(first, min(first + accumulate, count_batches)):
                if (rank, index) in dropped:
                    continue
                grads = torch.autograd.grad(_toy_loss(model, batches[rank][index]),
                                            list(model.parameters()))
                total = grads if total is None else [a + b for a, b in zip(total, grads)]
                chunks += 1
        if chunks:
            with torch.no_grad():
                for param, grad in zip(model.parameters(), total):
                    param -= lr * grad / chunks
            steps += 1
    return [p.detach().clone() for p in model.parameters()], steps


def _counting_hook(state, bucket):
    """A plain allreduce that counts how often DDP synchronizes (in ``state``)."""
    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

    state["calls"] += 1
    return default_hooks.allreduce_hook(None, bucket)


def _windows_worker(rank, out_dir, n, batch_size, accumulate, seed, lr, dropped,
                    compression="count"):
    distributed.setup()
    world = distributed.world()
    adapter = _ToyAdapter()
    sampler = ResumableSampler(n, seed=seed, rank=rank, world=world)
    sampler.set_epoch(1)
    loader = DataLoader(_Points(n), batch_size=batch_size, sampler=sampler, collate_fn=_collate)
    hook = {"calls": None}
    if compression == "count":
        ddp_model = train_mod._wrap_ddp(adapter, torch.device("cpu"),
                                        DDPConfig(grad_compression="none"))
        hook["calls"] = 0
        ddp_model.register_comm_hook(hook, _counting_hook)
    else:
        ddp_model = train_mod._wrap_ddp(adapter, torch.device("cpu"), DDPConfig(
            grad_compression=compression, powersgd_start_iter=2))
    optimizer = torch.optim.SGD(adapter.model.parameters(), lr=lr)

    calls = {"batch": -1}

    def transform(images, targets, config, pipeline):  # drops this rank's listed batches
        calls["batch"] += 1
        if (rank, calls["batch"]) in dropped:
            return [], []
        return images, targets

    train_mod._transform_train_batch = transform
    step_state = {"global_step": 0}
    stats = {}
    summary = train_mod.train_one_epoch(
        adapter, loader, optimizer, None, _toy_config(batch_size), torch.device("cpu"),
        apply_transform=True, step_state=step_state,
        plan=train_mod.StepPlan(batch_size=batch_size, accumulate_steps=accumulate, world=world),
        ddp_model=ddp_model, stats_out=stats,
    )
    torch.save({
        "params": [p.detach().clone() for p in adapter.model.parameters()],
        "global_step": step_state["global_step"], "summary": summary, "stats": stats,
        "syncs": hook["calls"], "seen": adapter.seen,
    }, Path(out_dir) / f"rank{rank}.pt")


class WindowTests(unittest.TestCase):
    N, BS, ACC, SEED, LR = 22, 2, 4, 3, 0.05  # 11 per rank: 6 batches, windows of 4 + 2

    def _group(self, dropped=frozenset(), compression="count"):
        with tempfile.TemporaryDirectory() as tmp:
            _run_group(_windows_worker, 2, tmp, self.N, self.BS, self.ACC, self.SEED, self.LR,
                       dropped, compression)
            return [torch.load(Path(tmp) / f"rank{r}.pt") for r in range(2)]

    def _assert_matches_reference(self, results, dropped=frozenset()):
        expected, steps = _reference(self.N, self.BS, self.ACC, 2, self.SEED, self.LR, dropped)
        for result in results:
            for got, want in zip(result["params"], expected):
                torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
            self.assertEqual(result["global_step"], steps)
            self.assertEqual(result["syncs"], 2)  # one allreduce per window, on every rank

    def test_one_step_per_window_on_the_mean_of_every_rank_s_chunks(self):
        results = self._group()
        self._assert_matches_reference(results)
        # Every sample of the epoch once, across the ranks; the stats are global.
        seen = results[0]["seen"] + results[1]["seen"]
        self.assertEqual(sorted(seen), list(range(self.N)))
        for result in results:
            self.assertEqual(result["summary"]["num_images"], self.N)
            self.assertEqual(result["stats"]["session_images"], self.N)
            self.assertIn("local_backwards", result["stats"]["sync"])

    def test_a_window_ending_empty_on_one_rank_still_joins_the_allreduce(self):
        # Rank 1: the first window's last batch is empty (its last chunk ran
        # under no_sync), and the whole second window is empty.
        dropped = frozenset({(1, 3), (1, 4), (1, 5)})
        self._assert_matches_reference(self._group(dropped), dropped)

    def test_every_compression_hook_trains_the_same_steps(self):
        expected, steps = _reference(self.N, self.BS, self.ACC, 2, self.SEED, self.LR)
        for compression, tolerance in (("bf16", 2e-2), ("fp16", 2e-3), ("powersgd", 1e-5)):
            results = self._group(compression=compression)
            for result in results:
                for got, want in zip(result["params"], expected):
                    torch.testing.assert_close(got, want, rtol=tolerance, atol=tolerance,
                                               msg=compression)
                self.assertEqual(result["global_step"], steps)
            for a, b in zip(results[0]["params"], results[1]["params"]):
                self.assertTrue(torch.equal(a, b), compression)  # ranks stay identical

    def test_a_window_empty_everywhere_takes_no_step(self):
        dropped = frozenset({(0, 4), (0, 5), (1, 4), (1, 5)})
        results = self._group(dropped)
        self._assert_matches_reference(results, dropped)
        self.assertEqual(results[0]["global_step"], 1)


class SingleProcessWindowTests(unittest.TestCase):
    def _epoch(self, plan, n=13, batch_size=2):
        adapter = _ToyAdapter()
        sampler = ResumableSampler(n, seed=4)
        sampler.set_epoch(1)
        loader = DataLoader(_Points(n), batch_size=batch_size, sampler=sampler,
                            collate_fn=_collate)
        optimizer = torch.optim.SGD(adapter.model.parameters(), lr=0.05)
        step_state = {"global_step": 0}
        train_mod.train_one_epoch(adapter, loader, optimizer, None, _toy_config(batch_size),
                                  torch.device("cpu"), step_state=step_state, plan=plan)
        return [p.detach() for p in adapter.model.parameters()], step_state["global_step"]

    def test_accumulation_without_ddp_matches_the_reference(self):
        params, steps = self._epoch(train_mod.StepPlan(batch_size=2, accumulate_steps=3))
        expected, expected_steps = _reference(13, 2, 3, 1, 4, 0.05)
        for got, want in zip(params, expected):
            torch.testing.assert_close(got, want)
        self.assertEqual(steps, expected_steps)

    def test_scale_one_is_the_per_chunk_loop_bit_for_bit(self):
        legacy, legacy_steps = self._epoch(None)
        planned, planned_steps = self._epoch(train_mod.StepPlan(batch_size=2))
        for a, b in zip(legacy, planned):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(legacy_steps, planned_steps)


# ── plan, config, small pieces ───────────────────────────────────────────────


def _plan_config(**training):
    base = {"batch_size": 4, "optimizer": {"lr": 0.001}, "warmup_steps": 100,
            "ema_decay": 0.999}
    base.update(training)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.yaml"
        path.write_text(yaml.safe_dump({
            "name": "x", "output_dir": tmp,
            "datasets": {"train": {"images": tmp, "labels": tmp, "classes": ["gun"]}},
            "models": [{"name": "yolox", "num_classes": 1}], "training": base,
        }))
        return load_config(path)


class PlanTests(unittest.TestCase):
    def test_the_target_effective_batch_survives_a_change_of_gpu_count(self):
        config = _plan_config(ddp={"target_effective_batch": 24})
        for world, accumulate in ((1, 6), (2, 3), (3, 2), (6, 1), (12, 1)):
            plan = train_mod.plan_steps(config, world)
            self.assertEqual(plan.accumulate_steps, accumulate)
        self.assertEqual(train_mod.plan_steps(config, 3).effective_batch, 24)

    def test_without_a_target_accumulate_steps_is_used_as_is(self):
        config = _plan_config(accumulate_steps=3)
        self.assertEqual(train_mod.plan_steps(config, 2).effective_batch, 4 * 3 * 2)

    def test_scaling_spans_the_same_images(self):
        config = _plan_config(ddp={"target_effective_batch": 16, "lr_scale": "sqrt"})
        plan = train_mod.plan_steps(config, 2)  # scale 4
        scaled = train_mod._config_for_plan(config, plan)
        self.assertAlmostEqual(scaled.training.optimizer.lr, 0.002)
        self.assertEqual(scaled.training.warmup_steps, 25)
        self.assertAlmostEqual(scaled.training.ema_decay, 0.999 ** 4)
        self.assertEqual(train_mod._ema_warmups(plan), 500)
        linear = _plan_config(ddp={"target_effective_batch": 16, "lr_scale": "linear"})
        self.assertAlmostEqual(
            train_mod._config_for_plan(linear, plan).training.optimizer.lr, 0.004)

    def test_one_gpu_without_accumulation_changes_nothing(self):
        config = _plan_config()
        plan = train_mod.plan_steps(config, 1)
        self.assertFalse(plan.windowed)
        self.assertIs(train_mod._config_for_plan(config, plan), config)

    def test_ddp_config_is_validated(self):
        config = _plan_config(ddp={"grad_compression": "PowerSGD", "powersgd_rank": 2})
        self.assertEqual(config.training.ddp.grad_compression, "powersgd")
        self.assertEqual(config.training.ddp.bucket_cap_mb, 25)
        self.assertEqual(_plan_config().training.ddp.grad_compression, "bf16")
        for bad in ({"grad_compression": "int8"}, {"lr_scale": "cube"},
                    {"powersgd_start_iter": 1}, {"target_effective_batch": 0}):
            with self.assertRaises(ValueError):
                _plan_config(ddp=bad)
        with self.assertRaises(ValueError):
            _plan_config(accumulate_steps=-1)


class ResumeCandidateTests(unittest.TestCase):
    def test_the_newest_checkpoint_wins_replica_or_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            train_mod.save_checkpoint({"epoch": 2, "partial_epoch": {"samples_done": 8}},
                                      run_dir / "last.pt")
            train_mod.save_checkpoint({"epoch": 2, "partial_epoch": {"samples_done": 16}},
                                      run_dir / ".replica" / "last.pt")
            path, state = train_mod._load_resume_checkpoint(run_dir, torch.device("cpu"))
            self.assertEqual(path, run_dir / ".replica" / "last.pt")
            train_mod.save_checkpoint({"epoch": 3}, run_dir / "last.pt")
            path, _ = train_mod._load_resume_checkpoint(run_dir, torch.device("cpu"))
            self.assertEqual(path, run_dir / "last.pt")

    def test_a_finished_run_is_found_in_a_replica_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            self.assertIsNone(train_mod._completed_result(run_dir))
            train_mod._write_yaml(run_dir / ".replica" / "result.yaml", {"run_name": "r"})
            self.assertEqual(train_mod._completed_result(run_dir)[1], {"run_name": "r"})


class RFDETRBoxCountTests(unittest.TestCase):
    def test_the_criterion_module_stops_reducing_across_ranks(self):
        from friendy_chachkalica.ml.adapters.rfdetr import _keep_box_count_local

        module = types.ModuleType("fake_rfdetr_criterion")
        module.is_dist_avail_and_initialized = lambda: True
        module.get_world_size = lambda: 4
        criterion_cls = type("SetCriterion", (), {"__module__": module.__name__})
        sys.modules[module.__name__] = module
        try:
            _keep_box_count_local(criterion_cls())
            self.assertFalse(module.is_dist_avail_and_initialized())
            self.assertEqual(module.get_world_size(), 1)
        finally:
            del sys.modules[module.__name__]


# ── end to end: train_experiment on a group ──────────────────────────────────

_BUILT = []


class _FakeAdapter(TrainForwardMixin):
    """A conv + BatchNorm model (so per-rank batch statistics exist) that
    predicts nothing and records which images it trained on."""

    supports_amp = False

    def __init__(self):
        self.model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.BatchNorm2d(4),
            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 1))
        self.seen = []
        self.steps = 0
        self.stop_after = None
        _BUILT.append(self)

    def to(self, device):
        self.model.to(device)
        return self

    def train(self, mode=True):
        self.model.train(mode)

    def eval(self):
        self.model.eval()

    def training_step(self, images, targets):
        self.model.train()
        self.seen.extend(Path(t["image_path"]).stem for t in targets)
        loss = self._train_forward(torch.stack(images)).pow(2).mean()
        self.steps += 1
        if self.stop_after is not None and self.steps == self.stop_after:
            train_mod._STOP.set()  # SIGTERM reaches this rank only
        return loss, {"l2": loss.detach()}

    def validation_step(self, images, targets):
        # Like every real adapter: validation never moves BatchNorm statistics.
        was_training = self.model.training
        self.model.eval()
        try:
            loss = self.model(torch.stack(images)).pow(2).mean()
        finally:
            self.model.train(was_training)
        return loss, {"l2": loss}

    def predict(self, images, score_threshold=None):
        return [torch.zeros((0, 6)) for _ in images]


def _use_fake_model(stop_after=None):
    def build(name, num_classes, **params):
        adapter = _FakeAdapter()
        adapter.stop_after = stop_after
        return adapter

    train_mod.build_model = build


def _record_writes():
    """Wrap the trainer's file writers: which paths did this process write?"""
    written = []
    for name in ("save_checkpoint", "_write_yaml", "_atomic_write_json"):
        original = getattr(train_mod, name)

        def wrapper(*args, _original=original, **kwargs):
            written.append(str(args[1] if _original.__name__ == "save_checkpoint" else args[0]))
            return _original(*args, **kwargs)

        wrapper.__name__ = original.__name__
        setattr(train_mod, name, wrapper)
    return written


def _make_dataset(root: Path, n: int) -> None:
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir(parents=True)
    rng = np.random.default_rng(n)
    for index in range(n):
        pixels = rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(root / "images" / f"img{index:03d}.png")
        (root / "labels" / f"img{index:03d}.txt").write_text("0 0.5 0.5 0.5 0.5\n")


def _write_config(tmp: Path, epochs=3, patience=None, n_train=24) -> Path:
    if not (tmp / "train").exists():
        _make_dataset(tmp / "train", n_train)
        _make_dataset(tmp / "val", 4)
    training = {
        "epochs": epochs, "batch_size": 2, "num_workers": 0, "device": "cpu", "seed": 7,
        "checkpoint_minutes": 1e-6,  # every optimizer step
        "optimizer": {"name": "sgd", "lr": 0.01},
        "ddp": {"grad_compression": "none", "target_effective_batch": 4},
    }
    if patience is not None:
        training["early_stopping_patience"] = patience
    path = tmp / "config.yaml"
    path.write_text(yaml.safe_dump({
        "name": "ddp_test", "output_dir": str(tmp / "out"),
        "datasets": {
            "train": {"name": "tr", "images": str(tmp / "train" / "images"),
                      "labels": str(tmp / "train" / "labels"), "classes": ["gun"]},
            "val": {"name": "va", "images": str(tmp / "val" / "images"),
                    "labels": str(tmp / "val" / "labels"), "classes": ["gun"]},
        },
        "models": [{"name": "fake", "num_classes": 1}],
        "training": training,
    }))
    return path


def _experiment_worker(rank, config_path, out_dir, resume, stop_after, stop_rank,
                       forget_checkpoints_on):
    _use_fake_model(stop_after if rank == stop_rank else None)
    written = _record_writes()
    if rank in forget_checkpoints_on:  # a machine that joins without the run's files
        train_mod._load_resume_checkpoint = lambda run_dir, device: (None, None)
    config = load_config(config_path)
    outcome = "done"
    try:
        train_mod.train_experiment(config, evaluate_after_train=False, resume=resume)
    except train_mod.TrainingStopped:
        outcome = "stopped"
    torch.save({"outcome": outcome, "written": written, "seen": _BUILT[-1].seen},
               Path(out_dir) / f"rank{rank}.pt")


def _run_dir(tmp: Path) -> Path:
    return next(path.parent for path in (tmp / "out").rglob("last.pt")
                if path.parent.name != ".replica")


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self._signals = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGUSR1)}
        self._build_model = train_mod.build_model

    def tearDown(self):
        for sig, handler in self._signals.items():
            signal.signal(sig, handler)
        train_mod.build_model = self._build_model
        train_mod._STOP.clear()
        train_mod._REGROUP.clear()

    def _group(self, tmp, resume=False, stop_after=None, stop_rank=1, forget_on=()):
        results = tmp / f"results-{time.monotonic_ns()}"
        results.mkdir()
        _run_group(_experiment_worker, 2, str(tmp / "config.yaml"), str(results), resume,
                   stop_after, stop_rank, tuple(forget_on))
        return [torch.load(results / f"rank{r}.pt") for r in range(2)]

    def _single(self, tmp, resume=False, stop_after=None):
        _use_fake_model(stop_after)
        try:
            train_mod.train_experiment(load_config(tmp / "config.yaml"),
                                       evaluate_after_train=False, resume=resume)
            outcome = "done"
        except train_mod.TrainingStopped:
            outcome = "stopped"
        finally:
            train_mod._STOP.clear()
        return outcome, _BUILT[-1].seen

    def test_rank_0_decides_and_writes_and_every_rank_stops_with_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _write_config(tmp, epochs=6, patience=2)
            results = self._group(tmp)
            self.assertEqual([r["outcome"] for r in results], ["done", "done"])
            run_dir = _run_dir(tmp)
            history = yaml.safe_load((run_dir / "history.yaml").read_text())
            # mAP stays 0, so epoch 1 is the best and patience 2 stops after 3.
            self.assertEqual([entry["epoch"] for entry in history], [1, 2, 3])
            for entry in history:
                self.assertEqual(entry["train"]["num_images"], 24)  # both ranks' images
                self.assertEqual((entry["world_size"], entry["effective_batch"]), (2, 4))
                self.assertGreater(entry["images_per_sec"], 0)
            # Rank 1 wrote nothing but its replicas.
            self.assertTrue(results[1]["written"])
            for path in results[1]["written"]:
                self.assertIn("/.replica/", path)
            self.assertTrue(any(p.endswith("history.yaml") for p in results[0]["written"]))
            # Same state in both: weights, EMA-free state, BatchNorm statistics too.
            main = torch.load(run_dir / "last.pt")
            replica = torch.load(run_dir / ".replica" / "last.pt")
            self.assertEqual(main["history"], replica["history"])
            self.assertEqual(main["global_step"], replica["global_step"])
            for key, value in main["model_state_dict"].items():
                self.assertTrue(torch.equal(value, replica["model_state_dict"][key]), key)

    def test_a_stop_on_one_rank_checkpoints_all_and_resumes_on_one_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _write_config(tmp, epochs=2)
            # 12 per rank = 6 one-batch windows; rank 1 is stopped after 3.
            results = self._group(tmp, stop_after=3)
            self.assertEqual([r["outcome"] for r in results], ["stopped", "stopped"])
            first_part = results[0]["seen"] + results[1]["seen"]
            self.assertEqual(len(first_part), 12)
            run_dir = _run_dir(tmp)
            # Resume from the replica only: the machine that was rank 1 carries on.
            (run_dir / "last.pt").unlink()
            (run_dir / "last.prev.pt").unlink(missing_ok=True)
            outcome, seen = self._single(tmp, resume=True)
            self.assertEqual(outcome, "done")
            epoch_1 = first_part + seen[:12]
            self.assertEqual(sorted(epoch_1), sorted(f"img{i:03d}" for i in range(24)))
            history = yaml.safe_load((run_dir / "history.yaml").read_text())
            self.assertEqual(history[0]["train"]["num_images"], 24)
            self.assertEqual(history[1]["world_size"], 1)
            state = torch.load(run_dir / "last.pt")
            # Effective batch 4 throughout: 24 images per epoch = 6 steps each.
            self.assertEqual(state["global_step"], 12)

    def test_a_run_stopped_on_one_gpu_resumes_on_two_one_of_them_without_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _write_config(tmp, epochs=1)
            # One GPU: accumulate 2 (effective batch 4); stopped after 2 steps.
            outcome, first_part = self._single(tmp, stop_after=4)
            self.assertEqual(outcome, "stopped")
            self.assertEqual(len(first_part), 8)
            # Rank 1 "has no files": it gets rank 0's checkpoint over the wire.
            results = self._group(tmp, resume=True, forget_on=(1,))
            self.assertEqual([r["outcome"] for r in results], ["done", "done"])
            rest = results[0]["seen"] + results[1]["seen"]
            self.assertEqual(sorted(first_part + rest), sorted(f"img{i:03d}" for i in range(24)))
            history = yaml.safe_load((_run_dir(tmp) / "history.yaml").read_text())
            self.assertEqual(history[0]["train"]["num_images"], 24)
            self.assertEqual(torch.load(_run_dir(tmp) / "last.pt")["global_step"], 6)


if __name__ == "__main__":
    unittest.main()
