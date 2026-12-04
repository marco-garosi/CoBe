from __future__ import annotations

import inspect
import logging

from torch import nn

logger = logging.getLogger(__name__)

_CHECKPOINT_FRAME_NAMES = frozenset({"recompute_fn", "_run_fn_with_dynamo_disabled"})


def enable_gradient_checkpointing(model: nn.Module) -> None:
    """Non-reentrant gradient checkpointing and no KV cache, on a transformers model (no-op on other modules)."""
    enable = getattr(model, "gradient_checkpointing_enable", None)
    if not callable(enable):
        logger.warning("%s has no gradient_checkpointing_enable: training without checkpointing", type(model).__name__)
        return
    enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    config = getattr(model, "config", None)
    if config is not None:
        config.use_cache = False


def get_use_cache(model: nn.Module) -> bool | None:
    """The model config's ``use_cache`` (None for modules without a transformers config)."""
    value = getattr(getattr(model, "config", None), "use_cache", None)
    return None if value is None else bool(value)


def set_use_cache(model: nn.Module, value: bool | None) -> None:
    """Set the model config's ``use_cache`` (no-op for None or modules without a transformers config)."""
    config = getattr(model, "config", None)
    if value is not None and config is not None:
        config.use_cache = value


def inside_checkpoint_recompute() -> bool:
    """True during the activation-checkpoint recompute pass of the backward (PRISM's frame inspection)."""
    frame = inspect.currentframe()
    depth = 0
    try:
        f = frame
        while f is not None and depth < 256:
            depth += 1
            co = f.f_code
            if co.co_name in _CHECKPOINT_FRAME_NAMES and "torch/utils/checkpoint" in co.co_filename.replace("\\", "/"):
                return True
            f = f.f_back
    finally:
        del frame
    return False
