"""CL states as stage outputs, and how to rebuild them in a stage body."""

from __future__ import annotations

import gc
import json
import logging
import os
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict

from cobe.cl.base import CLMethod, TaskSchedule
from cobe.models.base import MLLM
from cobe.runner.build import build_cl_method, build_model
from cobe.runner.stage import Stage, resolve_stage_fn
from cobe.typing import JSON

logger = logging.getLogger(__name__)

STATE_SUBDIR = "state"
PATCH_FILE = "patch.json"
FRESH_START_FILE = "fresh_start.json"


class StateSpec(BaseModel):
    """How to rebuild a CL state on top of its base model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: dict[str, Any]
    cl_method: dict[str, Any]
    task_ids: tuple[str, ...]
    first_index: int = 0

    def schedule(self) -> TaskSchedule:
        """The task schedule."""
        return TaskSchedule(task_ids=self.task_ids, first_index=self.first_index)

    def to_params(self) -> dict[str, JSON]:
        """JSON form for stage parameters."""
        data: dict[str, JSON] = self.model_dump(mode="json")
        return data


def state_spec(stage: Stage) -> StateSpec:
    """The :class:`StateSpec` of a state-producing stage made by the planner."""
    raw = stage.params.get("state")
    if not isinstance(raw, dict):
        msg = f"stage {stage.label or stage.key} ({stage.kind}) does not carry a 'state' spec"
        raise ValueError(msg)
    return StateSpec.model_validate(raw)


def state_dir(stage_dir: Path, subdir: str = STATE_SUBDIR) -> Path:
    """The CL state inside a state-producing stage's output directory (``subdir=""``: the directory itself)."""
    return stage_dir / subdir if subdir else stage_dir


def model_patches(state: Path) -> list[tuple[str, Path]]:
    """The model patches of a state directory: ``(function import path, absolute directory)`` in order."""
    path = state / PATCH_FILE
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else [data]
    return [(str(item["fn"]), Path(os.path.normpath(state / str(item["dir"])))) for item in items]


def apply_patches(model: MLLM, state: Path) -> int:
    """Apply a state's model patches to a loaded model (before its CL method is built); returns how many."""
    patches = model_patches(state)
    for fn, directory in patches:
        logger.info("model patch %s from %s", fn, directory)
        resolve_stage_fn(fn)(model, directory)
    return len(patches)


def carry_patches(source: Path, target: Path) -> None:
    """Make state ``target`` carry the model patches of state ``source`` (directories re-expressed relative to it)."""
    patches = model_patches(source)
    if not patches:
        return
    target.mkdir(parents=True, exist_ok=True)
    items = [{"fn": fn, "dir": os.path.relpath(directory, target)} for fn, directory in patches]
    (target / PATCH_FILE).write_text(json.dumps(items if len(items) > 1 else items[0], indent=1) + "\n")


def restore(spec: StateSpec, path: Path | None, device: torch.device | str = "cpu") -> tuple[MLLM, CLMethod]:
    """Build the model, load its weights, apply the state's model patches, build the CL method, load the state."""
    model = build_model(spec.model, device=device)
    model.load()
    if path is not None:
        apply_patches(model, path)
    method = build_cl_method(spec.cl_method, model, spec.schedule())
    if path is None:
        method.setup()
    elif (path / FRESH_START_FILE).exists():
        info = json.loads((path / FRESH_START_FILE).read_text(encoding="utf-8"))
        method.start_fresh(int(info["task"]))
    else:
        method.load_state(path)
    return model, method


_last: tuple[str, MLLM, CLMethod] | None = None


def restore_cached(spec: StateSpec, path: Path | None, device: torch.device | str = "cpu") -> tuple[MLLM, CLMethod]:
    """Like :func:`restore`, but reuse the previous result when called again with the same arguments."""
    global _last
    key = json.dumps([spec.to_params(), None if path is None else str(path.resolve()), str(device)], sort_keys=True)
    if _last is not None and _last[0] == key:
        return _last[1], _last[2]
    release_cached()
    model, method = restore(spec, path, device)
    _last = (key, model, method)
    return model, method


def release_cached() -> None:
    """Drop the state kept by :func:`restore_cached` and free its GPU memory."""
    global _last
    if _last is None:
        return
    _last = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
