"""Losses and optimizer-step helpers shared by the trainers."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping

import torch
import torch.nn.functional as F
from jaxtyping import Int
from torch import Tensor, nn

from cobe.typing import IGNORE_INDEX, Labels

logger = logging.getLogger(__name__)


def batch_to_device(
    batch: Mapping[str, Tensor], device: torch.device, float_dtype: torch.dtype, skip: tuple[str, ...] = ("labels",)
) -> dict[str, Tensor]:
    """Move a collated batch to ``device``; floating tensors (image pixels) are cast to ``float_dtype``."""
    out: dict[str, Tensor] = {}
    for key, value in batch.items():
        if key in skip:
            continue
        out[key] = value.to(device, dtype=float_dtype) if value.is_floating_point() else value.to(device)
    return out


def supervised_positions(labels: Labels) -> Int[Tensor, " pos"]:
    """Logit positions t (of any row) whose next label ``labels[:, t + 1]`` is supervised: ``logits_to_keep``."""
    return torch.nonzero(labels[:, 1:].ne(IGNORE_INDEX).any(dim=0), as_tuple=False).flatten()


def supervised_cross_entropy(model: nn.Module, inputs: Mapping[str, Tensor], labels: Labels) -> tuple[Tensor, int]:
    """HF's token-mean causal-LM cross-entropy of a batch, computed on the supervised positions only."""
    pos = supervised_positions(labels).to(labels.device)
    logits = model(**inputs, logits_to_keep=pos).logits
    target = labels[:, pos + 1]
    valid = target.ne(IGNORE_INDEX)
    n_tokens = int(valid.sum())
    loss = F.cross_entropy(logits[valid].float(), target[valid].long(), reduction="sum") / max(1, n_tokens)
    return loss, n_tokens


def gradient_norm(params: Iterable[nn.Parameter], max_norm: float) -> Tensor:
    """The gradients' total 2-norm (fp32), clipping in place only when ``max_norm > 0``."""
    grads = [q.grad.detach() for q in params if q.grad is not None]
    if not grads:
        return torch.zeros(())
    norm: Tensor = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in grads]))
    if not torch.isfinite(norm):
        return norm
    if max_norm > 0:
        coef = torch.clamp(max_norm / (norm + 1e-6), max=1.0)
        for g in grads:
            g.mul_(coef.to(g.dtype))
    return norm


def update_or_skip(optimizer: torch.optim.Optimizer, norm: Tensor, step: int, skipped: list[int], limit: int) -> bool:
    """Step the optimizer unless the gradient norm is non-finite (DeepSpeed ZeRO-2's overflow check)."""
    if torch.isfinite(norm):
        optimizer.step()
        return True
    skipped.append(step)
    if len(skipped) > limit:
        msg = f"non-finite gradient norm at steps {skipped}: more than {limit} skipped updates"
        raise FloatingPointError(msg)
    return False
