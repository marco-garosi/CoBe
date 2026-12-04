"""Continual-learning methods."""

from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from cobe.data.rows import Row
from cobe.models.base import MLLM


@dataclass(frozen=True, slots=True)
class TaskSchedule:
    """The task sequence a method instance will learn."""

    task_ids: tuple[str, ...]
    first_index: int = 0

    @property
    def num_tasks(self) -> int:
        """Total number of tasks in the sequence."""
        return len(self.task_ids)


class CLConfig(BaseModel):
    """Base configuration of a CL method."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = 42


@dataclass(frozen=True)
class TrainingPlan:
    """How a CL method learns the old tasks' rows a transfer method hands over at a swap."""

    old_tasks: int
    passes: Mapping[int, float] = field(default_factory=dict)
    lora_steps: int | None = None
    rows_of: Callable[[int], Sequence[Row]] | None = None

    def passes_for(self, task_index: int) -> float | None:
        """Epochs of an old task (``None``: the method's own recipe, or not an old task)."""
        if task_index >= self.old_tasks:
            return None
        return self.passes.get(task_index)

    def applies_to(self, task_index: int) -> bool:
        """True for the old tasks."""
        return task_index < self.old_tasks


class CLMethod(ABC):
    """A continual-learning method bound to one model."""

    Config: ClassVar[type[CLConfig]] = CLConfig
    registry_name: ClassVar[str]
    training_plan: TrainingPlan | None = None
    fresh_start_task: int | None = None

    def __init__(self, config: CLConfig, model: MLLM, schedule: TaskSchedule) -> None:
        self.config = config
        self.model = model
        self.schedule = schedule

    @abstractmethod
    def setup(self) -> None:
        """Attach a fresh trainable state to ``self.model`` (call before the first ``learn_task``)."""

    @abstractmethod
    def learn_task(self, task_index: int, rows: Sequence[Row], out_dir: Path) -> None:
        """Train on one task's rows, starting from the current state."""

    @abstractmethod
    def save_state(self, path: Path) -> None:
        """Save everything needed to rebuild the current state on top of the base model (rank 0 only)."""

    @abstractmethod
    def load_state(self, path: Path) -> None:
        """Load a state saved by :meth:`save_state` (replaces ``setup`` when resuming or evaluating)."""

    @contextlib.contextmanager
    def inference(self, task_index: int | None) -> Iterator[None]:
        """Context in which ``self.model`` answers as the current state."""
        del task_index
        yield

    @property
    def generation_batch_size(self) -> int | None:
        """Maximum rows per generation call (``1`` when routing depends on the whole call); ``None`` = no limit."""
        return None

    def routes_per_call(self, task_index: int | None) -> bool:
        """Whether answering under ``inference(task_index)`` routes each generation call from the call's rows together.
        """
        del task_index
        return False

    def route_call(self, rows: Sequence[Row]) -> None:
        """Route on ``rows`` as one generation call; the routing holds until the next call of this method."""
        del rows
        msg = f"{type(self).__name__} does not route per generation call"
        raise TypeError(msg)

    def start_fresh(self, after_task: int) -> None:
        """A fresh state standing for "after task ``after_task``"; the next ``learn_task(after_task + 1)`` starts
        there.
        """
        self.setup()
        self.fresh_start_task = after_task

    def set_training_plan(self, plan: TrainingPlan | None) -> None:
        """Use ``plan`` for the next ``learn_task`` calls on old tasks (``None``: the method's own recipe)."""
        self.training_plan = plan

    def sync_state(self) -> None:
        """Make non-parameter state identical across ranks (no-op by default)."""
