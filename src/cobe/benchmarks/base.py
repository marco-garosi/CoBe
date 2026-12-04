"""Benchmarks, tasks and scorers."""

from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from cobe.data.rows import Prediction, Row


class Split(enum.StrEnum):
    """Data splits a task may provide."""

    TRAIN = "train"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class ScoreResult:
    """The score of one task."""

    value: float
    metric: str
    details: Mapping[str, float] = field(default_factory=dict)
    num_rows: int = 0


class Scorer(ABC):
    """Scores predictions against a task's test rows."""

    version: ClassVar[str] = "1"

    @abstractmethod
    def score(self, predictions: Sequence[Prediction], rows: Sequence[Row]) -> ScoreResult:
        """Score ``predictions`` (matched to ``rows`` by ``uid``)."""


class Task(ABC):
    """One task of a benchmark."""

    def __init__(self, benchmark: str, name: str, title: str) -> None:
        self.benchmark = benchmark
        self.name = name
        self.title = title

    @property
    def id(self) -> str:
        """Global task id ``"<benchmark>/<name>"``."""
        return f"{self.benchmark}/{self.name}"

    @property
    @abstractmethod
    def splits(self) -> frozenset[Split]:
        """The splits this task provides."""

    @abstractmethod
    def rows(self, split: Split) -> Sequence[Row]:
        """Return the rows of ``split`` in the source file's order."""

    @abstractmethod
    def scorer(self) -> Scorer:
        """Return the scorer of this task's test split."""

    def clean_detail(self, training_benchmark: str) -> str | None:
        """The score detail holding this task's score on its questions that share no data with a training benchmark."""
        del training_benchmark
        return None

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.id!r})"


class BenchmarkConfig(BaseModel):
    """Base configuration of a benchmark."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    root: Path | None = None


class Benchmark(ABC):
    """A named collection of tasks with a default order."""

    Config: ClassVar[type[BenchmarkConfig]] = BenchmarkConfig
    registry_name: ClassVar[str]

    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config

    @abstractmethod
    def tasks(self) -> Sequence[Task]:
        """Return the tasks in the benchmark's default order."""

    def task(self, name: str) -> Task:
        """Return the task called ``name``."""
        for task in self.tasks():
            if task.name == name:
                return task
        known = ", ".join(t.name for t in self.tasks())
        msg = f"benchmark {self.registry_name!r} has no task {name!r}; tasks: {known}"
        raise KeyError(msg)
