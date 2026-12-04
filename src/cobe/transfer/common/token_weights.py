"""The training plan a swap stage hands to the new model's CL method."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict


TRAINING_FILE = "rows/training.json"


class SwapTraining(BaseModel):
    """A swap stage's training plan for the new model's CL method on the old tasks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passes_per_row: float | None = None
    passes_per_task: dict[str, float] | None = None
    lora_steps: int | None = None
    budget_rows: int | None = None
    rows: int | None = None

    def passes_for(self, task_index: int) -> float | None:
        """Epochs of old task ``task_index`` (per-task figure when present, else the global one)."""
        if self.passes_per_task is not None and str(task_index) in self.passes_per_task:
            return self.passes_per_task[str(task_index)]
        return self.passes_per_row


def write_training(out_dir: Path, plan: SwapTraining) -> None:
    """Write ``rows/training.json`` into a swap stage's output."""
    path = out_dir / TRAINING_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan.model_dump(mode="json"), indent=1), encoding="utf-8")


def read_training(swap_dir: Path) -> SwapTraining | None:
    """The training plan of a swap stage's output, or ``None`` when it has none."""
    path = swap_dir / TRAINING_FILE
    if not path.exists():
        return None
    return SwapTraining.model_validate_json(path.read_text(encoding="utf-8"))
