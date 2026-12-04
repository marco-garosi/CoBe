"""Experiment configuration: the schema YAML files are validated against."""

from __future__ import annotations

import enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

from cobe.models.base import GenerationConfig


class ComponentSpec(BaseModel):
    """A registered component by name, with its configuration fields inline."""

    model_config = ConfigDict(extra="allow", frozen=True)

    name: str

    def options(self) -> dict[str, Any]:
        """The component's configuration fields (everything except ``name``)."""
        return dict(self.model_extra or {})


def _model_reference(value: object) -> object:
    """A model given as a plain string is a model id: ``model: qwen2.5-vl-7b`` = ``{name: qwen2.5-vl-7b}``."""
    return {"name": value} if isinstance(value, str) else value


ModelSpec = Annotated[ComponentSpec, BeforeValidator(_model_reference)]


class SegmentSpec(BaseModel):
    """One model learning a contiguous part of the sequence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: ModelSpec
    tasks: int | None = Field(default=None, ge=1)
    cl_method: ComponentSpec | None = None


class Cells(enum.StrEnum):
    """Which cells of the (state x task) accuracy matrix to compute."""

    LOWER = "lower"
    DIAGONAL = "diagonal"
    FINAL = "final"
    FULL = "full"


class HeldoutScore(enum.StrEnum):
    """Which score of a held-out set the metrics report."""

    FULL = "full"
    CLEAN = "clean"


class HeldoutSpec(BaseModel):
    """Held-out evaluation sets, when to evaluate them, and which of their scores to report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sets: tuple[str, ...] = ()
    at: tuple[str, ...] = ("final",)
    score_on: HeldoutScore = HeldoutScore.FULL


class EvalSpec(BaseModel):
    """Evaluation plan."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cells: tuple[Cells, ...] = (Cells.DIAGONAL, Cells.FINAL)
    task_id_at_test: bool = False
    generation: GenerationConfig = GenerationConfig()
    heldout: HeldoutSpec = HeldoutSpec()
    batch_size: int = 8


class ResourceSpec(BaseModel):
    """Overrides of the scheduling needs of one stage kind (fields left unset keep the stage's own value)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gpus: int | None = Field(default=None, ge=0)
    cpus: int | None = Field(default=None, ge=1)
    time_minutes: int | None = Field(default=None, ge=1)
    distributed: bool | None = None
    memory_gb: int | None = Field(default=None, ge=1)


class ExperimentConfig(BaseModel):
    """A whole experiment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    tags: tuple[str, ...] = ()
    seed: int = 42
    sequence: str | tuple[str, ...]
    segments: tuple[SegmentSpec, ...]
    cl_method: ComponentSpec
    transfer: ComponentSpec | None = None
    eval: EvalSpec = EvalSpec()
    cluster: str | None = None
    resources: dict[str, ResourceSpec] = Field(default_factory=dict)
    kind: Literal["experiment"] = "experiment"

    @field_validator("segments")
    @classmethod
    def _check_segments(cls, segments: tuple[SegmentSpec, ...]) -> tuple[SegmentSpec, ...]:
        if not segments:
            msg = "an experiment needs at least one segment"
            raise ValueError(msg)
        for seg in segments[:-1]:
            if seg.tasks is None:
                msg = "every segment except the last must give its number of tasks"
                raise ValueError(msg)
        return segments

    @model_validator(mode="after")
    def _check_transfer(self) -> ExperimentConfig:
        if len(self.segments) > 1 and self.transfer is None:
            msg = "experiments with a model replacement need a transfer method"
            raise ValueError(msg)
        return self
