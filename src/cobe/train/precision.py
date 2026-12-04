from __future__ import annotations

import torch
from torch import nn


def enable_tf32(enabled: bool = True) -> None:
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled


def cast_floating_buffers(module: nn.Module, dtype: torch.dtype) -> None:
    """Cast the module's own floating-point buffers (not its children's) to ``dtype`` in place of the old ones."""
    for name, buf in list(module.named_buffers(recurse=False)):
        if buf.is_floating_point():
            setattr(module, name, buf.to(dtype))


def model_dtype(model: nn.Module) -> torch.dtype:
    """The compute dtype of a (frozen) base model: its input embeddings' dtype, else its first floating parameter's."""
    get = getattr(model, "get_input_embeddings", None)
    if callable(get):
        emb = get()
        weight = getattr(emb, "weight", None)
        if isinstance(weight, torch.Tensor):
            return weight.dtype
    for p in model.parameters():
        if p.is_floating_point():
            return p.dtype
    return torch.float32
