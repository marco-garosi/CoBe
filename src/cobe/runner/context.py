"""The concrete :class:`cobe.runner.stage.StageContext` handed to stage bodies."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from cobe.typing import JSON


class ExecContext:
    """Run-time view of one stage: where to write, its parameters and its inputs' directories."""

    def __init__(
        self,
        out_dir: Path,
        params: Mapping[str, JSON],
        inputs: Mapping[str, Path],
        *,
        rank: int = 0,
        world_size: int = 1,
        label: str = "",
        key: str = "",
    ) -> None:
        self._out_dir = out_dir
        self._params = params
        self._inputs = dict(inputs)
        self._rank = rank
        self._world_size = world_size
        self.label = label
        self.key = key

    @property
    def out_dir(self) -> Path:
        """Directory the stage writes into."""
        return self._out_dir

    @property
    def params(self) -> Mapping[str, JSON]:
        """The stage's parameters."""
        return self._params

    def input_dir(self, name: str) -> Path:
        """Output directory of the input called ``name``."""
        try:
            return self._inputs[name]
        except KeyError:
            known = ", ".join(sorted(self._inputs)) or "none"
            msg = f"stage {self.label or self.key} has no input {name!r}; inputs: {known}"
            raise KeyError(msg) from None

    @property
    def input_names(self) -> list[str]:
        """Names of the inputs."""
        return sorted(self._inputs)

    @property
    def rank(self) -> int:
        """Rank of this process."""
        return self._rank

    @property
    def world_size(self) -> int:
        """Number of processes."""
        return self._world_size
