"""Stage bodies shared by transfer methods."""

from __future__ import annotations

import json

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from cobe.benchmarks.base import Split
from cobe.runner.build import get_task
from cobe.runner.stage import Stage, StageContext
from cobe.transfer.common.memory import DRAWS, draw

MEMORY_KIND = "transfer.memory"


def write_json(path: Path, obj: object) -> None:
    """Write JSON atomically (temporary file, then rename)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    """Read a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def memory(ctx: StageContext) -> None:
    """The stored rows of one old task, drawn while its data exists."""
    p = ctx.params
    cfg = cast(Mapping[str, Any], p["memory"])
    task = get_task(str(p["task_id"]))
    rows = draw(
        task.rows(Split.TRAIN),
        task.rows(Split.TEST),
        task_index=int(cast(int, p["task_index"])),
        task_id=task.id,
        size=int(cfg["size"]),
        seed=DRAWS[str(cfg["draw"])],
    )
    write_json(ctx.out_dir / "stored.json", rows)


def memory_stage(task_id: str, task_index: int, draw_name: str, size: int) -> Stage:
    """The memory stage of one old task (shared by every method that uses the same draw)."""
    from cobe.runner.stage import Resources

    return Stage(
        kind=MEMORY_KIND,
        fn="cobe.transfer.common.stages:memory",
        params={"task_id": task_id, "task_index": task_index, "memory": {"draw": draw_name, "size": size}},
        resources=Resources(cpus=2, time_minutes=20),
        label=f"transfer.memory[{task_id}]",
    )


def find_input(stage: Stage, kind: str) -> Stage:
    """The stage of ``kind`` among ``stage`` and its inputs (depth first)."""
    if stage.kind == kind:
        return stage
    for child in stage.inputs.values():
        try:
            return find_input(child, kind)
        except KeyError:
            continue
    msg = f"no {kind} stage under {stage.label or stage.kind}"
    raise KeyError(msg)
