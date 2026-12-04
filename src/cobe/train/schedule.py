"""Learning-rate schedule: HF's cosine with linear warm-up, applied by hand before every optimizer step."""

from __future__ import annotations

import math


def cosine_lr(step: int, total: int, warmup: int) -> float:
    """HF ``get_cosine_schedule_with_warmup``'s factor at optimizer step ``step`` (0-based; HF's first step has lr 0).
    """
    if step < warmup:
        return float(step) / float(max(1, warmup))
    progress = float(step - warmup) / float(max(1, total - warmup))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def warmup_steps(total: int, ratio: float) -> int:
    """Warm-up length ``ceil(ratio x total)``."""
    return math.ceil(ratio * total)
