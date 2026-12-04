"""Stage files: a JSON document that fully describes one stage, so a fresh process can run it."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cobe.runner.cache import Cache, read_json, write_json
from cobe.runner.stage import Resources, Stage

FORMAT = 1


@dataclass(frozen=True, slots=True)
class InputRef:
    """An input of a stage file: the input stage's kind, key and output directory."""

    kind: str
    key: str
    dir: str


@dataclass(frozen=True)
class StageFile:
    """Everything needed to run one stage in a fresh process."""

    key: str
    kind: str
    label: str
    fn: str
    version: str
    params: dict[str, Any]
    inputs: dict[str, InputRef]
    resources: dict[str, Any]
    cache_root: str
    plugins: tuple[str, ...] = ()
    run_dir: str | None = None
    format: int = field(default=FORMAT)

    @classmethod
    def from_stage(
        cls,
        stage: Stage,
        cache: Cache,
        *,
        resources: Resources | None = None,
        plugins: Sequence[str] = (),
        run_dir: Path | None = None,
    ) -> StageFile:
        """Describe ``stage`` for a fresh process."""
        return cls(
            key=stage.key,
            kind=stage.kind,
            label=stage.label,
            fn=stage.fn,
            version=stage.version,
            params=dict(stage.params),
            inputs={
                name: InputRef(kind=inp.kind, key=inp.key, dir=str(cache.dir(inp)))
                for name, inp in sorted(stage.inputs.items())
            },
            resources=dataclasses.asdict(resources or stage.resources),
            cache_root=str(cache.root),
            plugins=tuple(plugins),
            run_dir=None if run_dir is None else str(run_dir),
        )

    @property
    def resources_obj(self) -> Resources:
        """The resources as a :class:`Resources`."""
        return Resources(**self.resources)

    def to_json(self) -> dict[str, Any]:
        """JSON form."""
        data = dataclasses.asdict(self)
        data["plugins"] = list(self.plugins)
        return data

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> StageFile:
        """Inverse of :meth:`to_json`."""
        if int(data.get("format", FORMAT)) != FORMAT:
            msg = f"unsupported stage file format {data.get('format')!r}"
            raise ValueError(msg)
        return cls(
            key=str(data["key"]),
            kind=str(data["kind"]),
            label=str(data.get("label", "")),
            fn=str(data["fn"]),
            version=str(data.get("version", "1")),
            params=dict(data.get("params", {})),
            inputs={name: InputRef(**ref) for name, ref in dict(data.get("inputs", {})).items()},
            resources=dict(data.get("resources", {})),
            cache_root=str(data["cache_root"]),
            plugins=tuple(data.get("plugins", ())),
            run_dir=data.get("run_dir"),
        )

    def write(self, path: Path) -> Path:
        """Write the file (atomically) and return its path."""
        write_json(path, self.to_json())
        return path

    @classmethod
    def read(cls, path: Path) -> StageFile:
        """Read a stage file."""
        return cls.from_json(read_json(path))
