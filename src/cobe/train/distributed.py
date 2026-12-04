"""Distributed helpers for ``torchrun`` data parallelism with gradients all-reduced by hand."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable

import torch
import torch.distributed as dist
from torch import nn

logger = logging.getLogger(__name__)


def is_initialized() -> bool:
    """True when a default process group exists."""
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    """This process's rank (0 without a process group)."""
    return dist.get_rank() if is_initialized() else 0


def world_size() -> int:
    """Number of processes (1 without a process group)."""
    return dist.get_world_size() if is_initialized() else 1


def local_rank() -> int:
    """``LOCAL_RANK`` from torchrun's environment (0 when absent)."""
    return int(os.environ.get("LOCAL_RANK", "0"))


def init_from_env(backend: str | None = None) -> bool:
    if is_initialized():
        return True
    if "LOCAL_RANK" not in os.environ:
        return False
    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    if backend == "nccl":
        torch.cuda.set_device(local_rank())
    dist.init_process_group(backend)
    logger.debug("process group %s: rank %d of %d", backend, rank(), world_size())
    return True


def all_reduce_gradients(params: Iterable[nn.Parameter]) -> None:
    """Average the gradients over the ranks in place: ``all_reduce(SUM)`` then ``/= world``, parameter by parameter."""
    if not is_initialized():
        return
    world = world_size()
    for q in params:
        if q.grad is not None:
            dist.all_reduce(q.grad)
            q.grad /= world


def max_over_ranks(value: float, device: torch.device) -> float:
    """``value``'s maximum over the ranks (all-reduce MAX); the value itself without a process group."""
    if not is_initialized():
        return value
    t = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def broadcast_int(value: int, device: torch.device, src: int = 0) -> int:
    """Rank ``src``'s ``value`` on every rank (NCCL needs ``device`` to be the rank's CUDA device)."""
    if not is_initialized() or world_size() == 1:
        return value
    t = torch.tensor([value], dtype=torch.int64, device=device)
    dist.broadcast(t, src=src)
    return int(t.item())


def broadcast_object[T](obj: T, src: int = 0) -> T:
    """Rank ``src``'s picklable object on every rank (the object itself without a process group)."""
    if not is_initialized() or world_size() == 1:
        return obj
    payload: list[T | None] = [obj if rank() == src else None]
    dist.broadcast_object_list(payload, src=src)
    out = payload[0]
    assert out is not None
    return out


def barrier() -> None:
    """Synchronise the ranks (no-op without a process group)."""
    if is_initialized() and world_size() > 1:
        dist.barrier()


def destroy() -> None:
    """Destroy the default process group if one exists."""
    if is_initialized():
        dist.destroy_process_group()
