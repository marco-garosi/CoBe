from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

ATTEMPT_ENV = "COBE_ATTEMPT"


def attempt_id() -> str:
    """The current attempt's id: ``$COBE_ATTEMPT``, else ``$SLURM_JOB_ID``, else the process id."""
    return os.environ.get(ATTEMPT_ENV) or os.environ.get("SLURM_JOB_ID") or str(os.getpid())


class EventLog:
    """Append-only JSON-lines log of training steps."""

    def __init__(self, path: Path, enabled: bool = True) -> None:
        self.path = path
        self.enabled = enabled

    def write(self, **fields: Any) -> None:
        """Append one event; ``time`` is added first."""
        if not self.enabled:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {"time": time.time(), **fields}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")


class LossWindow:
    """The per-step losses since the last log line; :meth:`mean` then :meth:`reset` at every log line."""

    def __init__(self, values: list[float] | None = None) -> None:
        self.values: list[float] = list(values or [])

    def append(self, value: float) -> None:
        """Record one step's loss."""
        self.values.append(value)

    def mean(self) -> float:
        """Mean of the recorded losses (NaN when empty)."""
        return sum(self.values) / len(self.values) if self.values else float("nan")

    def reset(self) -> None:
        """Forget the recorded losses."""
        self.values = []
