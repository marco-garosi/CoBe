"""Build registered components from their JSON specs (``{"name": ..., **config}``)."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, cast

import torch
from pydantic import BaseModel

from cobe.benchmarks.base import Benchmark, Task
from cobe.cl.base import CLMethod, TaskSchedule
from cobe.models.base import MLLM
from cobe.paths import checkpoint_map, resolve_checkpoint
from cobe.registry import BENCHMARKS, CL_METHODS, MLLMS, TRANSFER_METHODS
from cobe.transfer.base import TransferMethod

DATA_ENV = "COBE_DATA"


def _localise(value: Any, mapping: Mapping[str, str]) -> Any:
    """Replace checkpoint ids found in ``mapping`` by their local directories, recursively."""
    if isinstance(value, str):
        return resolve_checkpoint(value) if value in mapping else value
    if isinstance(value, Mapping):
        return {k: _localise(v, mapping) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(_localise(v, mapping) for v in value)
    return value


def _split(spec: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Split a spec into its registered name and its options, with mapped checkpoint ids made local."""
    options = dict(spec)
    name = str(options.pop("name"))
    mapping = checkpoint_map()
    if mapping:
        options = {k: _localise(v, mapping) for k, v in options.items()}
    return name, options


def _config[C: BaseModel](cls: type[C], options: Mapping[str, Any]) -> C:
    """Validate ``options`` into ``cls``, then localise mapped checkpoint ids among the filled-in defaults too."""
    config = cls(**options)
    mapping = checkpoint_map()
    if not mapping:
        return config
    dumped = config.model_dump()
    localised = _localise(dumped, mapping)
    return config if localised == dumped else cls(**localised)


def build_model(spec: Mapping[str, Any], device: torch.device | str = "cpu") -> MLLM:
    """Instantiate (without loading weights) the model described by ``spec``."""
    name, options = _split(spec)
    cls = cast(type[MLLM], MLLMS.get(name))
    return cls(_config(cls.Config, options), device=device)


def build_cl_method(spec: Mapping[str, Any], model: MLLM, schedule: TaskSchedule) -> CLMethod:
    """Instantiate the CL method described by ``spec`` on ``model``."""
    name, options = _split(spec)
    cls = cast(type[CLMethod], CL_METHODS.get(name))
    return cls(_config(cls.Config, options), model, schedule)


def build_transfer(spec: Mapping[str, Any]) -> TransferMethod:
    """Instantiate the transfer method described by ``spec``, its checkpoint ids kept as written."""
    name = str(spec["name"])
    options = {k: v for k, v in spec.items() if k != "name"}
    cls = cast(type[TransferMethod], TRANSFER_METHODS.get(name))
    return cls(cls.Config(**options))


@cache
def build_benchmark(name: str, root: str | None = None) -> Benchmark:
    """Instantiate a benchmark by name (``root`` defaults to ``$COBE_DATA/<name>`` when the env var is set)."""
    cls = cast(type[Benchmark], BENCHMARKS.get(name))
    if root is None and os.environ.get(DATA_ENV):
        candidate = Path(os.environ[DATA_ENV]) / name
        root = str(candidate) if candidate.exists() else None
    config = cls.Config(root=Path(root)) if root is not None else cls.Config()
    return cls(config)


def get_task(task_id: str, roots: Mapping[str, str] | None = None) -> Task:
    """Return the task with global id ``"<benchmark>/<task>"``."""
    bench, _, task = task_id.partition("/")
    if not task:
        msg = f"task ids look like '<benchmark>/<task>', got {task_id!r}"
        raise ValueError(msg)
    root = None if roots is None else roots.get(bench)
    return build_benchmark(bench, root).task(task)


def resolve_sequence(sequence: str | Sequence[str]) -> list[str]:
    """Expand a sequence spec into global task ids."""
    items = [sequence] if isinstance(sequence, str) else list(sequence)
    out: list[str] = []
    for item in items:
        if "/" in item:
            out.append(item)
            continue
        name, sl = item, None
        if item.endswith("]") and "[" in item:
            name, _, rest = item.partition("[")
            start, _, stop = rest[:-1].partition(":")
            sl = slice(int(start) if start else None, int(stop) if stop else None)
        tasks = [t.id for t in build_benchmark(name).tasks()]
        out.extend(tasks[sl] if sl is not None else tasks)
    if len(set(out)) != len(out):
        msg = f"task sequence repeats a task: {out}"
        raise ValueError(msg)
    return out
