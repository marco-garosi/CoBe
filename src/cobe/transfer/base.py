"""Transfer methods: carrying what an old model learned to the model that replaces it."""

from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from cobe.runner.stage import Stage


class SwapOutput(enum.StrEnum):
    """What a transfer method's swap stage produces."""

    ROWS = "rows"
    STATE = "state"


class TransferConfig(BaseModel):
    """Base configuration of a transfer method."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = 42


@dataclass(frozen=True, slots=True)
class TaskEndContext:
    """What ``on_task_end`` may use for old task ``task_index``."""

    task_index: int
    task_id: str
    old_model: Mapping[str, object]
    old_state: Stage
    cl_method: Mapping[str, object]
    task_ids: Sequence[str] = ()
    first_index: int = 0


@dataclass(frozen=True, slots=True)
class SwapContext:
    """What ``at_swap`` may use."""

    old_task_ids: Sequence[str]
    bequests: Sequence[Stage | None]
    old_final_state: Stage
    new_model: Mapping[str, object]
    cl_method: Mapping[str, object]


class TransferMethod(ABC):
    """A transfer method (registered with ``@transfer_method``)."""

    Config: ClassVar[type[TransferConfig]] = TransferConfig
    registry_name: ClassVar[str]
    output: ClassVar[SwapOutput] = SwapOutput.ROWS

    def __init__(self, config: TransferConfig) -> None:
        self.config = config

    def on_task_end(self, ctx: TaskEndContext) -> Stage | None:
        """Return the stage that builds task ``ctx.task_index``'s bequest (``None``: nothing to do then)."""
        del ctx
        return None

    @abstractmethod
    def at_swap(self, ctx: SwapContext) -> Stage:
        """Return the stage producing the new model's training rows (or state) for the old tasks."""
