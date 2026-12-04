"""The CoBe transfer method: per-task bequests built during continual learning, learned by the new model at the swap.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, cast

from cobe.registry import transfer_method
from cobe.runner.stage import Resources, Stage
from cobe.transfer.base import SwapContext, SwapOutput, TaskEndContext, TransferConfig, TransferMethod
from cobe.transfer.cobe.config import CoBeConfig
from cobe.transfer.common.stages import find_input, memory_stage
from cobe.typing import JSON

_STAGES = "cobe.transfer.cobe.stages"
SELECT_VERSION = "2"
STORED_DRAW_SIZE = 256


def _json(obj: object) -> JSON:
    """A JSON-safe deep copy (component specs arrive as plain mappings)."""
    value: JSON = json.loads(json.dumps(obj, sort_keys=True, default=str))
    return value


@transfer_method("cobe")
class CoBe(TransferMethod):
    """CoBe: bequests of retrieved public images, written questions and the old model's answers."""

    Config: ClassVar[type[TransferConfig]] = CoBeConfig
    output: ClassVar[SwapOutput] = SwapOutput.ROWS

    def __init__(self, config: TransferConfig) -> None:
        cfg = config if isinstance(config, CoBeConfig) else CoBeConfig.model_validate(config.model_dump())
        super().__init__(cfg)
        self.cfg: CoBeConfig = cfg

    def _retrieval(self) -> JSON:
        return _json(self.cfg.retrieval.model_dump(mode="json"))

    def _selection(self) -> JSON:
        return _json(self.cfg.selection.model_dump(mode="json"))

    def pool_stages(self) -> list[Stage]:
        """One embedding stage per pool (shared by every task and experiment that uses the same pool and encoder)."""
        retrieval = self.cfg.retrieval
        params_common = {
            "model": retrieval.model,
            "pool_batch_size": retrieval.pool_batch_size,
            "workers": retrieval.workers,
        }
        return [
            Stage(
                kind="cobe.pool_embed",
                fn=f"{_STAGES}:pool_embed",
                params={"pool": _json(pool.model_dump(mode="json")), "retrieval": _json(params_common)},
                resources=Resources(gpus=1, cpus=8, time_minutes=720, distributed=True),
                label=f"cobe.pool_embed[{pool.name}]",
            )
            for pool in retrieval.pools
        ]

    def task_stages(self, ctx: TaskEndContext) -> dict[str, Stage]:
        """Every stage of task ``ctx.task_index``'s bequest, by name (``collect`` is the bequest)."""
        cfg = self.cfg
        task: dict[str, JSON] = {"task_id": ctx.task_id, "task_index": ctx.task_index}
        tag = f"[{ctx.task_id}]"
        task_ids = list(ctx.task_ids) or list(cast(Sequence[str], ctx.old_state.params.get("task_ids", ())))
        if not task_ids:
            msg = "CoBe's answering stage needs the experiment's task sequence (TaskEndContext.task_ids)"
            raise ValueError(msg)
        old_model = _json(ctx.old_model)
        pools = {f"pool_{i}": s for i, s in enumerate(self.pool_stages())}

        info = Stage(
            kind="cobe.task_info",
            fn=f"{_STAGES}:task_info",
            params={**task, "selection": self._selection()},
            resources=Resources(cpus=2, time_minutes=30),
            label=f"cobe.task_info{tag}",
        )
        embed = Stage(
            kind="cobe.task_embed",
            fn=f"{_STAGES}:task_embed",
            params={"retrieval": self._retrieval()},
            inputs={"task_info": info},
            resources=Resources(gpus=1, cpus=8, time_minutes=90),
            label=f"cobe.task_embed{tag}",
        )
        cover = Stage(
            kind="cobe.coverage",
            fn=f"{_STAGES}:coverage",
            params={"retrieval": self._retrieval()},
            inputs={"task_embed": embed, **pools},
            resources=Resources(gpus=1, cpus=8, time_minutes=180, memory_gb=120),
            label=f"cobe.coverage{tag}",
        )
        select = Stage(
            kind="cobe.select",
            fn=f"{_STAGES}:select",
            version=SELECT_VERSION,
            params={"retrieval": self._retrieval(), "selection": self._selection()},
            inputs={"coverage": cover, "task_info": info, **pools},
            resources=Resources(cpus=8, time_minutes=180, memory_gb=120),
            label=f"cobe.select{tag}",
        )
        writer = _json(cfg.writer.model_dump(mode="json"))
        wrows = Stage(
            kind="cobe.writer_rows",
            fn=f"{_STAGES}:writer_rows_stage",
            params={**task, "writer": _json({"rows": cfg.writer.rows, "prompt": cfg.writer.prompt})},
            resources=Resources(cpus=2, time_minutes=20),
            label=f"cobe.writer_rows{tag}",
        )
        wtrain = Stage(
            kind="cobe.writer_train",
            fn=f"{_STAGES}:writer_train",
            params={"old_model": old_model, "writer": _json({"lora": cfg.writer.lora})},
            inputs={"writer_rows": wrows},
            resources=Resources(gpus=2, cpus=16, time_minutes=120, distributed=True),
            label=f"cobe.writer_train{tag}",
        )
        write = Stage(
            kind="cobe.write",
            fn=f"{_STAGES}:write",
            params={**task, "old_model": old_model, "writer": writer},
            inputs={"writer_train": wtrain, "select": select},
            resources=Resources(gpus=cfg.writer.gpus, cpus=16, time_minutes=360, distributed=True),
            label=f"cobe.write{tag}",
        )
        quest = Stage(
            kind="cobe.questions",
            fn=f"{_STAGES}:questions",
            params={"task_id": ctx.task_id, "gate": _json(cfg.gate.model_dump(mode="json"))},
            inputs={"write": write, "select": select, "writer_rows": wrows},
            resources=Resources(cpus=2, time_minutes=20),
            label=f"cobe.questions{tag}",
        )
        answer = Stage(
            kind="cobe.answer",
            fn=f"{_STAGES}:answer",
            params={
                **task,
                "old_model": old_model,
                "cl_method": _json(ctx.cl_method),
                "task_ids": _json(task_ids),
                "first_index": ctx.first_index,
                "answer": _json(cfg.answer.model_dump(mode="json")),
            },
            inputs={"questions": quest, "old_state": ctx.old_state},
            resources=Resources(gpus=cfg.answer.gpus, cpus=16, time_minutes=720, distributed=True),
            label=f"cobe.answer{tag}",
        )
        collect = Stage(
            kind="cobe.collect",
            fn=f"{_STAGES}:collect",
            inputs={"answer": answer, "questions": quest, "task_info": info},
            resources=Resources(cpus=2, time_minutes=20),
            label=f"cobe.collect{tag}",
        )
        return {
            "task_info": info,
            "task_embed": embed,
            "coverage": cover,
            "select": select,
            "writer_rows": wrows,
            "writer_train": wtrain,
            "write": write,
            "questions": quest,
            "answer": answer,
            "collect": collect,
        }

    def on_task_end(self, ctx: TaskEndContext) -> Stage:
        """Return the stage that builds task ``ctx.task_index``'s bequest (the checked answers)."""
        return self.task_stages(ctx)["collect"]

    def at_swap(self, ctx: SwapContext) -> Stage:
        """Return the stage that writes ``rows/<task index>.jsonl`` for every old task from the bequests."""
        bequests: dict[str, Stage] = {}
        for i, stage in enumerate(ctx.bequests):
            if stage is None:
                msg = f"CoBe needs a bequest for every old task; task {ctx.old_task_ids[i]} has none"
                raise ValueError(msg)
            bequests[f"bequest_{i}"] = stage
        n_old = len(ctx.old_task_ids)
        selection: dict[str, Any] = {"k_min": self.cfg.selection.k_min}
        if self.cfg.rows.with_memory:
            selection.update(
                per_image=self.cfg.selection.per_image,
                rule=self.cfg.selection.rule,
                near_copy=self.cfg.retrieval.near_copy,
            )
            for i, stage in enumerate(ctx.bequests):
                assert stage is not None
                bequests[f"task_info_{i}"] = find_input(stage, "cobe.task_info")
                bequests[f"coverage_{i}"] = find_input(stage, "cobe.coverage")
                bequests[f"memory_{i}"] = memory_stage(
                    ctx.old_task_ids[i], i, "A", max(STORED_DRAW_SIZE, self.cfg.rows.m0)
                )
        params: dict[str, Any] = {
            "old_tasks": n_old,
            "total_rows": self.cfg.rows.total_rows(n_old),
            "rows": _json(self.cfg.rows.model_dump(mode="json")),
            "selection": _json(selection),
        }
        if self.cfg.swap_plan.active:
            params["swap_plan"] = _json(self.cfg.swap_plan.model_dump(mode="json"))
        return Stage(
            kind="cobe.rows",
            fn=f"{_STAGES}:swap_rows",
            params=cast(Mapping[str, JSON], params),
            inputs=bequests,
            resources=Resources(cpus=2, time_minutes=30),
            label="cobe.rows",
        )
