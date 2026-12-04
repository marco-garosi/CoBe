"""Built-in stage bodies: learn a task, generate answers, score them, gather metrics."""

from __future__ import annotations

import dataclasses
import json
import logging
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict

from cobe.benchmarks.base import Split
from cobe.data.rows import Prediction, Row, load_rows, read_jsonl, write_jsonl
from cobe.eval.cells import StateRow
from cobe.eval.metrics import compute_metrics
from cobe.models.base import GenerationConfig
from cobe.runner import distributed
from cobe.runner.build import get_task
from cobe.runner.cache import read_json, write_json
from cobe.runner.stage import StageContext
from cobe.runner.states import StateSpec, carry_patches, restore, restore_cached, state_dir

logger = logging.getLogger(__name__)

LEARN_VERSION = "1"
GENERATE_VERSION = "1"
SCORE_VERSION = "1"
METRICS_VERSION = "2"

ANSWERS_FILE = "answers.jsonl"
SCORE_FILE = "score.json"
MATRIX_FILE = "matrix.json"


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RowsSource(_Params):
    """Where a ``cl.learn`` stage gets its rows."""

    source: Literal["benchmark", "input"]
    task_id: str
    split: Split = Split.TRAIN
    input: str | None = None
    file: str | None = None


class LearnParams(_Params):
    """Parameters of ``cl.learn``."""

    state: StateSpec
    task_index: int
    task_id: str
    rows: RowsSource
    init: Literal["setup", "input"]
    init_subdir: str = "state"
    seed: int
    code_versions: dict[str, str] = {}


class GenerateParams(_Params):
    """Parameters of ``eval.generate``."""

    state: StateSpec
    state_subdir: str = "state"
    task_id: str
    task_index: int | None
    task_id_at_test: bool
    generation: GenerationConfig
    batch_size: int
    split: Split = Split.TEST
    code_versions: dict[str, str] = {}


class ScoreParams(_Params):
    """Parameters of ``eval.score``."""

    task_id: str
    split: Split = Split.TEST
    scorer_version: str


class CellRef(_Params):
    """A score input of the metrics stage."""

    state: str
    task: str
    input: str


class StateInfo(_Params):
    """A matrix row as the metrics stage sees it."""

    label: str
    own: tuple[str, ...] = ()
    seen: tuple[str, ...] = ()


class MetricsParams(_Params):
    """Parameters of ``metrics``."""

    tasks: tuple[str, ...]
    states: tuple[StateInfo, ...]
    cells: tuple[CellRef, ...] = ()
    heldout_tasks: tuple[str, ...] = ()
    heldout_states: tuple[str, ...] = ()
    heldout: tuple[CellRef, ...] = ()
    heldout_score_on: Literal["full", "clean"] = "full"
    heldout_clean_for: str | None = None
    heldout_clean_details: dict[str, str] = {}


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _rows(ctx: StageContext, source: RowsSource) -> list[Row]:
    if source.source == "benchmark":
        return list(get_task(source.task_id).rows(source.split))
    if source.input is None or source.file is None:
        msg = "rows from an input need 'input' and 'file'"
        raise ValueError(msg)
    return load_rows(ctx.input_dir(source.input) / source.file)


def cl_learn(ctx: StageContext) -> None:
    """Learn one task with the CL method, starting from the previous state, and save the new state."""
    from cobe.cl.base import TrainingPlan
    from cobe.transfer.common.token_weights import read_training

    params = LearnParams.model_validate(dict(ctx.params))
    seed_everything(params.seed)
    init_dir = state_dir(ctx.input_dir("prev"), params.init_subdir) if params.init == "input" else None
    model, method = restore(params.state, init_dir, distributed.device())
    rows = _rows(ctx, params.rows)
    plan = None
    if params.rows.source == "input" and params.rows.input is not None:
        swap_dir = ctx.input_dir(params.rows.input)
        training = read_training(swap_dir)
        if training is not None:
            old = len(list((swap_dir / "rows").glob("[0-9]*.jsonl")))

            def rows_of(k: int, swap_dir: Path = swap_dir) -> list[Row]:
                return load_rows(swap_dir / "rows" / f"{k}.jsonl")

            passes = {k: p for k in range(old) if (p := training.passes_for(k)) is not None}
            plan = TrainingPlan(
                old_tasks=old,
                passes=passes,
                lora_steps=training.lora_steps,
                rows_of=rows_of,
            )
            logger.info(
                "swap training plan: %d old tasks, passes %s, LoRA steps %s",
                old,
                passes,
                training.lora_steps,
            )
    method.set_training_plan(plan)
    logger.info(
        "learning task %d (%s) from %d rows with %s on %s",
        params.task_index,
        params.task_id,
        len(rows),
        method.registry_name,
        model.name,
    )
    work = ctx.out_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    method.learn_task(params.task_index, rows, work)
    distributed.barrier()
    if ctx.rank == 0:
        method.save_state(ctx.out_dir / "state")
        if init_dir is not None:
            carry_patches(init_dir, ctx.out_dir / "state")
    distributed.barrier()


def _done_uids(out_dir: Path) -> set[str]:
    done: set[str] = set()
    for shard in sorted(out_dir.glob("answers.rank*.jsonl")):
        done.update(str(item["uid"]) for item in read_jsonl(shard))
    return done


def _merge_answers(out_dir: Path, rows: Sequence[Row]) -> None:
    by_uid: dict[str, dict[str, Any]] = {}
    shards = sorted(out_dir.glob("answers.rank*.jsonl"))
    for shard in shards:
        for item in read_jsonl(shard):
            by_uid[str(item["uid"])] = item
    missing = [r.uid for r in rows if r.uid not in by_uid]
    if missing:
        msg = f"{len(missing)} rows have no answer (first: {missing[:5]})"
        raise RuntimeError(msg)
    write_jsonl(out_dir / ANSWERS_FILE, (by_uid[r.uid] for r in rows))
    for shard in shards:
        shard.unlink()


def eval_generate(ctx: StageContext) -> None:
    """Answer a task's test rows with a CL state; rows are sharded across ranks and gathered in row order."""
    from cobe.train.resume import StageStoppedError, stop_due

    params = GenerateParams.model_validate(dict(ctx.params))
    path = state_dir(ctx.input_dir("state"), params.state_subdir)
    model, method = restore_cached(params.state, path, distributed.device())
    rows = list(get_task(params.task_id).rows(params.split))
    limit = method.generation_batch_size
    batch_size = max(1, min(params.batch_size, limit) if limit else params.batch_size)
    done = _done_uids(ctx.out_dir)
    distributed.barrier()
    todo = [r for r in rows if r.uid not in done]
    mine = todo[ctx.rank :: ctx.world_size]
    logger.info(
        "answering %s: %d rows (%d already done), %d on this rank, batch %d",
        params.task_id,
        len(rows),
        len(done),
        len(mine),
        batch_size,
    )
    shard = ctx.out_dir / f"answers.rank{ctx.rank}.jsonl"
    task_index = params.task_index if params.task_id_at_test else None
    with method.inference(task_index), shard.open("a", encoding="utf-8") as handle:
        for start in range(0, len(mine), batch_size):
            batch = mine[start : start + batch_size]
            predictions = model.generate(batch, params.generation)
            if [p.uid for p in predictions] != [r.uid for r in batch]:
                msg = f"{model.name}.generate returned predictions that do not match the batch's rows"
                raise RuntimeError(msg)
            for prediction in predictions:
                handle.write(json.dumps(dataclasses.asdict(prediction), ensure_ascii=False) + "\n")
            handle.flush()
            if start + batch_size < len(mine) and stop_due():
                logger.info("time limit near: %d of this rank's %d rows answered", start + len(batch), len(mine))
                raise StageStoppedError
    distributed.barrier()
    if ctx.rank == 0:
        _merge_answers(ctx.out_dir, rows)
    distributed.barrier()


def eval_score(ctx: StageContext) -> None:
    """Score the answers of one task (CPU)."""
    params = ScoreParams.model_validate(dict(ctx.params))
    if ctx.rank != 0:
        return
    task = get_task(params.task_id)
    rows = list(task.rows(params.split))
    predictions = [Prediction(**item) for item in read_jsonl(ctx.input_dir("answers") / ANSWERS_FILE)]
    scorer = task.scorer()
    if scorer.version != params.scorer_version:
        logger.warning(
            "scorer of %s is version %s, planned with %s", params.task_id, scorer.version, params.scorer_version
        )
    result = scorer.score(predictions, rows)
    write_json(
        ctx.out_dir / SCORE_FILE,
        {
            "task_id": params.task_id,
            "split": str(params.split),
            "value": result.value,
            "metric": result.metric,
            "details": dict(result.details),
            "num_rows": result.num_rows,
            "scorer": type(scorer).__name__,
            "scorer_version": scorer.version,
        },
    )
    logger.info("%s: %s = %.2f on %d rows", params.task_id, result.metric, result.value, result.num_rows)


def read_score(stage_dir: Path) -> float:
    """The headline value of an ``eval.score`` output."""
    data: dict[str, Any] = read_json(stage_dir / SCORE_FILE)
    return float(data["value"])


def read_clean_score(stage_dir: Path, detail: str) -> float | None:
    """The clean-subset score of an ``eval.score`` output (its ``details[detail]``), ``None`` when absent."""
    data: dict[str, Any] = read_json(stage_dir / SCORE_FILE)
    value = (data.get("details") or {}).get(detail)
    return None if value is None else float(value)


def metrics(ctx: StageContext) -> None:
    """Gather scores into the matrix and compute the CL metrics."""
    params = MetricsParams.model_validate(dict(ctx.params))
    if ctx.rank != 0:
        return
    scores = {(c.state, c.task): read_score(ctx.input_dir(c.input)) for c in params.cells}
    held = {(c.state, c.task): read_score(ctx.input_dir(c.input)) for c in params.heldout}
    clean: dict[tuple[str, str], float] = {}
    for c in params.heldout:
        detail = params.heldout_clean_details.get(c.task)
        if detail is None:
            continue
        value = read_clean_score(ctx.input_dir(c.input), detail)
        if value is not None:
            clean[(c.state, c.task)] = value
            continue
        msg = (
            f"the score of {c.task} at {c.state} has no {detail!r} in its details: no question of the set is clean for "
            f"{params.heldout_clean_for!r}, or its data carry no overlap flags (prepare the set again)"
        )
        if params.heldout_score_on == "clean":
            raise ValueError(msg)
        logger.warning("%s; the clean score is left empty", msg)
    result = compute_metrics(
        [StateRow(s.label, s.own, s.seen) for s in params.states],
        params.tasks,
        scores,
        heldout_states=params.heldout_states,
        heldout_tasks=params.heldout_tasks,
        heldout_scores=held,
        heldout_clean_scores=clean,
        heldout_score_on=params.heldout_score_on,
        heldout_clean_for=params.heldout_clean_for,
    )
    write_json(ctx.out_dir / MATRIX_FILE, result.to_json())
    (ctx.out_dir / "matrix.csv").write_text(result.to_csv(), encoding="utf-8")
