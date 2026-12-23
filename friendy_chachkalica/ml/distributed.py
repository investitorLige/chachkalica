"""Multi-GPU (DDP) plumbing for the trainer. Every helper is a no-op outside torchrun.

A DDP launch is ``python -m torch.distributed.run ... run.py cfg`` (``service.py``
``/train_ddp``). torchrun sets ``RANK``/``WORLD_SIZE``/``LOCAL_RANK``;
:func:`setup` turns them into two process groups:

* the default group (NCCL on GPUs) carries the gradients and the small per-step
  agreements. Its timeout is short (``NCCL_TIMEOUT_MIN``), so a dead peer cannot
  hang the survivors for long;
* a gloo group with a long timeout (``WAIT_TIMEOUT_MIN``) carries everything that
  may legitimately take a while on one rank while the others wait: rank 0's
  validation, the crop-cache build, model download skew before the DDP wrap,
  and resume agreement.

A WORLD_SIZE of 1 (torchrun with one GPU, or no torchrun) is "not distributed":
no process group is created and the trainer runs exactly as it always has.
"""
from __future__ import annotations

import os
from datetime import timedelta
from typing import Any, List, Optional

import torch
import torch.distributed as dist

#: The default (gradient) group's timeout. The orchestrator normally stops the
#: survivors of a lost peer well before this fires.
NCCL_TIMEOUT_MIN = float(os.environ.get("FC_DDP_TIMEOUT_MIN", "10"))
#: The gloo group's timeout: long enough for rank 0's slowest validation pass.
WAIT_TIMEOUT_MIN = float(os.environ.get("FC_DDP_WAIT_TIMEOUT_MIN", "360"))

_STATE: dict = {"wait_group": None}


def env_world() -> int:
    return int(os.environ.get("WORLD_SIZE", "1") or 1)


def setup(backend: Optional[str] = None) -> bool:
    """Join the process group when launched by torchrun with more than one GPU.

    Idempotent. Returns whether this process is distributed. ``backend``
    (or ``FC_DDP_BACKEND``) overrides the default — NCCL with CUDA, else gloo.
    """
    if is_active():
        return True
    if env_world() <= 1:
        return False
    local = local_rank()
    backend = backend or os.environ.get("FC_DDP_BACKEND") or (
        "nccl" if torch.cuda.is_available() else "gloo")
    kwargs: dict = {"backend": backend, "timeout": timedelta(minutes=NCCL_TIMEOUT_MIN)}
    if backend == "nccl":
        torch.cuda.set_device(local)
        # Binding the device makes NCCL connect eagerly: a peer that cannot be
        # reached fails here, at startup, not at the first gradient.
        kwargs["device_id"] = torch.device("cuda", local)
    dist.init_process_group(**kwargs)
    _STATE["wait_group"] = dist.new_group(
        backend="gloo", timeout=timedelta(minutes=WAIT_TIMEOUT_MIN))
    print(f"[ddp] rank {rank()}/{world()} (local {local}) joined: backend={backend} "
          f"timeout={NCCL_TIMEOUT_MIN:g}min wait_timeout={WAIT_TIMEOUT_MIN:g}min", flush=True)
    return True


def is_active() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    return dist.get_rank() if is_active() else 0


def world() -> int:
    return dist.get_world_size() if is_active() else 1


def local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0") or 0)


def is_main() -> bool:
    return rank() == 0


def comm_device() -> torch.device:
    """Where tensors for the default group live (NCCL needs them on the GPU)."""
    if is_active() and dist.get_backend() == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def barrier() -> None:
    """Wait for every rank, on the long-timeout group."""
    if is_active():
        dist.barrier(group=_STATE["wait_group"])


def all_reduce_sum(values: List[float]) -> List[float]:
    """Element-wise sum over ranks, on the default group (fast; short timeout)."""
    if not is_active():
        return list(values)
    tensor = torch.tensor(values, dtype=torch.float64, device=comm_device())
    dist.all_reduce(tensor)
    return tensor.tolist()


def broadcast_obj(obj: Any, src: int = 0) -> Any:
    """``obj`` from rank ``src`` on every rank, on the long-timeout group: the
    other ranks may wait here for as long as ``src`` needs (validation)."""
    if not is_active():
        return obj
    box = [obj if rank() == src else None]
    dist.broadcast_object_list(box, src=src, group=_STATE["wait_group"])
    return box[0]


def all_gather_obj(obj: Any) -> List[Any]:
    """Every rank's ``obj``, in rank order, on the long-timeout group."""
    if not is_active():
        return [obj]
    out: List[Any] = [None] * world()
    dist.all_gather_object(out, obj, group=_STATE["wait_group"])
    return out


def broadcast_tensors(tensors: List[torch.Tensor], src: int = 0) -> None:
    """Overwrite ``tensors`` in place with rank ``src``'s values, one flat
    broadcast per dtype (BatchNorm keeps hundreds of tiny buffers)."""
    if not is_active() or not tensors:
        return
    device = comm_device()
    by_dtype: dict = {}
    for tensor in tensors:
        by_dtype.setdefault(tensor.dtype, []).append(tensor)
    for dtype, group in by_dtype.items():
        flat = torch.cat([t.detach().reshape(-1).to(device) for t in group])
        dist.broadcast(flat, src=src)
        offset = 0
        for tensor in group:
            count = tensor.numel()
            tensor.data.copy_(flat[offset:offset + count].view_as(tensor))
            offset += count


def cleanup() -> None:
    if is_active():
        try:
            dist.destroy_process_group()
        except Exception as exc:  # noqa: BLE001 - shutting down anyway
            print(f"[ddp] destroy_process_group failed: {exc}", flush=True)
    _STATE["wait_group"] = None
