"""SAME's recipe: PRISM's ``config/methods/same.py`` tables and the training settings of its ``run.py``."""

from __future__ import annotations

from typing import Any, Literal

import torch
from pydantic import Field

from cobe.cl.base import CLConfig

Preset = Literal["ucit", "coin", "trigap"]

RANKS: dict[str, tuple[int, int]] = {"ucit": (48, 96), "coin": (64, 128), "trigap": (80, 160)}
BENCHMARK_TASKS: dict[str, int] = {"ucit": 6, "coin": 8, "trigap": 10}
BATCH_TABLES: dict[str, dict[int, int]] = {
    "ucit": {0: 8, 1: 6, 2: 6, 3: 6, 4: 6, 5: 6},
    "coin": dict.fromkeys(range(8), 12),
    "trigap": {0: 12, **dict.fromkeys(range(1, 10), 8)},
}
DEFAULT_BATCH = 6

_DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}


class SAMEConfig(CLConfig):
    """SAME's configuration (defaults: PRISM's UCIT recipe)."""

    preset: Preset = "ucit"
    r: int | None = Field(default=None, ge=1)
    alpha: float | None = None
    dropout: float = 0.05
    tau_score: float = 0.1
    curvature_mu: float = 0.9
    window_size: int = Field(default=3, ge=1)
    max_components: int = Field(default=64, ge=1)
    cumulative_energy_ratio: float = 0.9
    clip_checkpoint: str = "openai/clip-vit-large-patch14-336"
    clip_feature_dim: int = 768
    clip_dtype: Literal["bfloat16", "float32"] = "bfloat16"
    per_device_batch: int | dict[int, int] | None = None
    lr: float = 2e-4
    warmup_ratio: float = 0.03
    max_grad_norm: float = 0.0
    epochs: float = 1.0
    max_steps: int | None = Field(default=None, ge=1)
    stop_after: int | None = Field(default=None, ge=1)
    max_skipped: int = 10
    num_workers: int = Field(default=4, ge=0)
    log_every: int = Field(default=10, ge=1)
    gradient_checkpointing: bool = True
    tf32: bool = True
    buffer_dtype: Literal["bfloat16", "float32"] = "bfloat16"
    weights_dtype: Literal["bfloat16", "float32"] = "bfloat16"

    def rank_alpha(self) -> tuple[int, float]:
        """The rank and alpha in force (explicit values, else the preset's)."""
        r, alpha = RANKS[self.preset]
        return (self.r if self.r is not None else r), (self.alpha if self.alpha is not None else float(alpha))

    def batch_for(self, task_index: int) -> int:
        """Per-device batch of a task (explicit value or table, else the preset's table, else 6)."""
        table = self.per_device_batch
        if isinstance(table, int):
            return table
        if table is None:
            table = BATCH_TABLES[self.preset]
        return int(table.get(task_index, DEFAULT_BATCH))

    def same_dict(self, expert_num: int) -> dict[str, Any]:
        """The ``"same"`` entry of ``same_config.json``."""
        r, alpha = self.rank_alpha()
        return {
            "r": r,
            "alpha": int(alpha) if float(alpha).is_integer() else alpha,
            "dropout": self.dropout,
            "expert_num": int(expert_num),
            "curvature_mu": self.curvature_mu,
            "window_size": self.window_size,
            "max_components": self.max_components,
            "cumulative_energy_ratio": self.cumulative_energy_ratio,
            "tau_score": self.tau_score,
        }

    @property
    def torch_buffer_dtype(self) -> torch.dtype:
        """:attr:`buffer_dtype` as a torch dtype."""
        return _DTYPES[self.buffer_dtype]

    @property
    def torch_weights_dtype(self) -> torch.dtype:
        """:attr:`weights_dtype` as a torch dtype."""
        return _DTYPES[self.weights_dtype]

    @property
    def torch_clip_dtype(self) -> torch.dtype:
        """:attr:`clip_dtype` as a torch dtype."""
        return _DTYPES[self.clip_dtype]
