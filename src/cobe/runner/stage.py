"""Stages: the cached, schedulable units of work every experiment is compiled into."""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

from cobe.typing import JSON

EXTERNAL_KIND = "external"


@dataclass(frozen=True, slots=True)
class Resources:
    """What a stage needs to run."""

    gpus: int = 0
    cpus: int = 4
    time_minutes: int = 60
    distributed: bool = False
    memory_gb: int | None = None


class StageContext(Protocol):
    """What a stage function receives at run time."""

    @property
    def out_dir(self) -> Path:
        """Directory the stage writes into (empty at start; published atomically on success)."""
        ...

    @property
    def params(self) -> Mapping[str, JSON]:
        """The stage's parameters."""
        ...

    def input_dir(self, name: str) -> Path:
        """Output directory of the input stage called ``name``."""
        ...

    @property
    def rank(self) -> int:
        """Rank of this process (0 when not distributed)."""
        ...

    @property
    def world_size(self) -> int:
        """Number of processes (1 when not distributed)."""
        ...


StageFn = Callable[[StageContext], None]


@dataclass(frozen=True)
class Stage:
    """A node of an experiment's graph."""

    kind: str
    fn: str
    params: Mapping[str, JSON] = field(default_factory=dict)
    inputs: Mapping[str, Stage] = field(default_factory=dict)
    version: str = "1"
    resources: Resources = field(default_factory=Resources)
    label: str = ""

    @functools.cached_property
    def key(self) -> str:
        """Content key: hash of kind, version, params and the inputs' keys."""
        payload: dict[str, Any] = {
            "kind": self.kind,
            "version": self.version,
            "params": self.params,
            "inputs": {name: stage.key for name, stage in sorted(self.inputs.items())},
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:20]

    @property
    def is_external(self) -> bool:
        """True for a stage standing for an existing directory (see :func:`external_stage`)."""
        return self.kind == EXTERNAL_KIND

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Stage) and other.key == self.key


def stage_fn(func: Callable[..., object]) -> str:
    """Return the import path of a stage body, for :attr:`Stage.fn`."""
    return f"{func.__module__}:{func.__qualname__}"


def resolve_stage_fn(path: str) -> StageFn:
    """Import the stage body named by ``"package.module:function"``."""
    module_name, sep, attr = path.partition(":")
    if not sep or not attr:
        msg = f"stage function paths look like 'package.module:function', got {path!r}"
        raise ValueError(msg)
    obj: object = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return cast(StageFn, obj)


def _fingerprint(path: Path) -> str:
    """Cheap content fingerprint of a directory or file: relative names, sizes and modification times."""
    entries: list[tuple[str, int, int]] = []
    if path.is_file():
        st = path.stat()
        entries.append((path.name, st.st_size, st.st_mtime_ns))
    elif path.is_dir():
        for root, dirs, files in os.walk(path, followlinks=True):
            dirs.sort()
            for name in sorted(files):
                full = Path(root) / name
                try:
                    st = full.stat()
                except OSError:
                    continue
                entries.append((str(full.relative_to(path)), st.st_size, st.st_mtime_ns))
    blob = json.dumps(entries, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:20]


def external_stage(path: Path, label: str = "") -> Stage:
    """A stage standing for an existing directory (e.g. a CL state trained elsewhere)."""
    resolved = path.expanduser().resolve()
    return Stage(
        kind=EXTERNAL_KIND,
        fn="",
        params={"path": str(resolved), "fingerprint": _fingerprint(resolved)},
        label=label or resolved.name,
    )


def topological(roots: Iterable[Stage]) -> list[Stage]:
    """Return every stage reachable from ``roots``, inputs before the stages that read them, without duplicates."""
    seen: set[str] = set()
    order: list[Stage] = []
    for root in roots:
        stack: list[tuple[Stage, bool]] = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                if node.key not in seen:
                    seen.add(node.key)
                    order.append(node)
                continue
            if node.key in seen:
                continue
            stack.append((node, True))
            for _, child in sorted(node.inputs.items(), reverse=True):
                if child.key not in seen:
                    stack.append((child, False))
    return order
