"""Process-group helpers for stages launched under torchrun (data parallel, one process per GPU)."""

from __future__ import annotations

import logging
import os

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def env_world_size() -> int:
    """``WORLD_SIZE`` set by torchrun (1 otherwise)."""
    return int(os.environ.get("WORLD_SIZE", "1"))


def local_rank() -> int:
    """``LOCAL_RANK`` set by torchrun (0 otherwise)."""
    return int(os.environ.get("LOCAL_RANK", "0"))


def init_distributed() -> bool:
    """Join the torchrun process group if there is one and it is not joined yet."""
    if env_world_size() <= 1 or (dist.is_available() and dist.is_initialized()):
        return False
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank())
        backend = "nccl"
    else:
        backend = "gloo"
    dist.init_process_group(backend=backend)
    logger.info("joined process group: rank %d of %d (%s)", rank(), world_size(), backend)
    return True


def destroy() -> None:
    """Leave the process group if joined."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _active() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    """Global rank (0 without a process group)."""
    return dist.get_rank() if _active() else 0


def world_size() -> int:
    """Number of processes (1 without a process group)."""
    return dist.get_world_size() if _active() else 1


def barrier() -> None:
    """Wait for every rank (no-op without a process group)."""
    if _active():
        dist.barrier()


def broadcast[T](value: T, src: int = 0) -> T:
    """Send a picklable value from rank ``src`` to every rank."""
    if not _active():
        return value
    box: list[object] = [value]
    dist.broadcast_object_list(box, src=src)
    return box[0]


def device() -> torch.device:
    """This process's device: its local GPU under CUDA, else the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda", local_rank())
    return torch.device("cpu")
