"""Configuration of the CoBe transfer method."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cobe.transfer.base import TransferConfig


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PoolSpec(_Frozen):
    """One public image pool."""

    name: str
    root: str | None = None


DEFAULT_POOLS: tuple[PoolSpec, ...] = (PoolSpec(name="cc12m"), PoolSpec(name="cosyn-400k"), PoolSpec(name="wit"))


class RetrievalConfig(_Frozen):
    """Embedding and nearest-neighbour search (pool embedding, task embedding, coverage)."""

    pools: tuple[PoolSpec, ...] = DEFAULT_POOLS
    model: str = "facebook/dinov2-large"
    pool_batch_size: int = 512
    task_batch_size: int = 256
    workers: int = 7
    neighbours: int = 100
    near_copy: float = 0.96
    checks: bool = True


class SelectionConfig(_Frozen):
    """Which pool images a task's bequest asks the old model about."""

    rule: Literal["rank", "radius"] = "rank"
    per_image: int = 3
    k_min: int = 3
    max_images: int = 8000
    closed_set_new_share: float = 0.01
    seed: int = 0


def _default_writer_lora() -> dict[str, Any]:
    return {
        "r": 16,
        "alpha": 32.0,
        "dropout": 0.05,
        "train_projector": True,
        "lr": 2e-4,
        "projector_lr": 2e-5,
        "warmup_ratio": 0.03,
        "max_grad_norm": 0.0,
        "per_device_batch": 16,
        "global_batch": 64,
        "max_steps": 62,
        "order": "modality_length_grouped",
        "seed": 42,
    }


class WriterConfig(_Frozen):
    """The per-task question writer and the questions it writes."""

    rows: int = 4000
    prompt: str = "Write a question about this image."
    lora: dict[str, Any] = Field(default_factory=_default_writer_lora)
    temperature: float = 0.9
    top_p: float = 0.95
    top_k: int = 0
    max_new_tokens: int = 384
    batch_size: int = 8
    seed: int = 42
    gpus: int = 2


class GateConfig(_Frozen):
    """The question gate: do the written questions look like the task's own?"""

    min_kept: float = 0.9
    min_fixed: float = 0.9
    min_options_ratio: float = 0.7
    options_task_share: float = 0.2
    min_distinct: float = 0.3


class AnswerConfig(_Frozen):
    """How the old model, as it was right after the task, answers the written questions."""

    max_new_tokens: int = 128
    batch_size: int = 1
    give_task_id: bool = True
    gpus: int = 2


class RowsConfig(_Frozen):
    """The new model's training rows at the swap."""

    rows_seen: int | None = None
    rows_per_three_tasks: int = 10432
    rows_multiple: int = 64
    confidence_filter: bool = True
    label_balance: bool = True
    budget: int = 0
    m0: int = 0
    real_share: float = 0.0
    max_real_repeats: int = 9
    seed: int = 0

    @model_validator(mode="after")
    def _check_memory(self) -> RowsConfig:
        if self.budget < 0 or self.m0 < 0 or self.max_real_repeats < 0 or not 0.0 <= self.real_share <= 1.0:
            msg = "budget, m0 and max_real_repeats must be >= 0 and real_share in [0, 1]"
            raise ValueError(msg)
        return self

    @property
    def with_memory(self) -> bool:
        """True for the stored-real-rows arm."""
        return bool(self.budget or self.m0 or self.real_share)

    def total_rows(self, old_tasks: int) -> int:
        """Length of the training list for ``old_tasks`` old tasks."""
        if self.rows_seen is not None:
            return self.rows_seen
        half = self.rows_multiple // 2
        return (self.rows_per_three_tasks * old_tasks // 3 + half) // self.rows_multiple * self.rows_multiple


class SwapPlanConfig(_Frozen):
    """How the new model's CL method learns the old tasks' rows (a training plan written beside the rows)."""

    passes: float | None = Field(default=None, gt=0)
    lora_steps: int | Literal["one_pass"] | None = None
    lora_batch: int = Field(default=64, ge=1)

    @property
    def active(self) -> bool:
        """True when a plan is written."""
        return self.passes is not None or self.lora_steps is not None


class CoBeConfig(TransferConfig):
    """Configuration of the CoBe transfer method."""

    retrieval: RetrievalConfig = RetrievalConfig()
    selection: SelectionConfig = SelectionConfig()
    writer: WriterConfig = WriterConfig()
    gate: GateConfig = GateConfig()
    answer: AnswerConfig = AnswerConfig()
    rows: RowsConfig = RowsConfig()
    swap_plan: SwapPlanConfig = SwapPlanConfig()
