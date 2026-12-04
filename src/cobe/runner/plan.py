"""Compile an experiment (or an evaluation-only config) into its stage graph."""

from __future__ import annotations

import dataclasses
import fnmatch
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from cobe.eval.cells import StateRow, resolve_at, select_cells
from cobe.eval.metrics import benchmark_of
from cobe.experiment import ComponentSpec, ExperimentConfig, HeldoutScore, ResourceSpec
from cobe.models.ids import display_name, resolve_model
from cobe.registry import CL_METHODS, MLLMS, TRANSFER_METHODS, Registry, RegistryError
from cobe.runner import builtin
from cobe.runner.build import build_transfer, get_task, resolve_sequence
from cobe.runner.stage import Resources, Stage, stage_fn, topological
from cobe.runner.states import STATE_SUBDIR, StateSpec
from cobe.transfer.base import SwapContext, SwapOutput, TaskEndContext

DEFAULT_RESOURCES: dict[str, Resources] = {
    "cl.learn": Resources(gpus=1, cpus=8, time_minutes=8 * 60, distributed=True),
    "eval.generate": Resources(gpus=1, cpus=8, time_minutes=2 * 60, distributed=True),
    "eval.score": Resources(gpus=0, cpus=4, time_minutes=30),
    "metrics": Resources(gpus=0, cpus=1, time_minutes=10),
}


class PlanError(ValueError):
    """Raised when an experiment cannot be compiled."""


@dataclass(frozen=True)
class StateNode:
    """A model state the plan can evaluate."""

    label: str
    stage: Stage
    spec: StateSpec
    subdir: str = STATE_SUBDIR
    own: tuple[str, ...] = ()
    seen: tuple[str, ...] = ()
    segment: int = 0
    in_matrix: bool = True

    @property
    def row(self) -> StateRow:
        """The state as a matrix row."""
        return StateRow(self.label, self.own, self.seen)


@dataclass(frozen=True)
class CellNode:
    """One evaluated (state, task) cell: its generation and scoring stages."""

    state: str
    task: str
    generate: Stage
    score: Stage


@dataclass
class Plan:
    """The compiled graph of an experiment or evaluation."""

    name: str
    kind: str
    task_ids: tuple[str, ...]
    matrix_tasks: tuple[str, ...]
    states: list[StateNode]
    extra_states: list[StateNode] = field(default_factory=list)
    cells: list[CellNode] = field(default_factory=list)
    heldout_tasks: tuple[str, ...] = ()
    heldout_states: tuple[str, ...] = ()
    heldout: list[CellNode] = field(default_factory=list)
    heldout_score_on: str = HeldoutScore.FULL.value
    heldout_clean_for: str | None = None
    heldout_clean_details: dict[str, str] = field(default_factory=dict)
    metrics: Stage | None = None
    labels: dict[str, str] = field(default_factory=dict)
    resources: Mapping[str, ResourceSpec] = field(default_factory=dict)
    models: tuple[str, ...] = ()

    def targets(self) -> list[Stage]:
        """Stages the plan must produce (states, scores, metrics); their inputs follow."""
        out = [node.stage for node in self.states]
        out.extend(cell.score for cell in self.cells)
        out.extend(cell.score for cell in self.heldout)
        if self.metrics is not None:
            out.append(self.metrics)
        return out

    def stages(self) -> list[Stage]:
        """Every stage of the graph in execution order (inputs first, no duplicates)."""
        return topological(self.targets())


    def label(self, stage: Stage) -> str:
        """Readable label of a stage (planner label, else the stage's own, else kind and key prefix)."""
        return self.labels.get(stage.key) or stage.label or f"{stage.kind}:{stage.key[:8]}"

    def find(self, label_or_key: str) -> Stage:
        """Return the stage with this label or key."""
        for stage in self.stages():
            if label_or_key in (stage.key, self.label(stage)):
                return stage
        msg = f"no stage labelled {label_or_key!r} in the plan"
        raise KeyError(msg)

    def state(self, label: str) -> StateNode:
        """Return the state node called ``label``."""
        for node in [*self.states, *self.extra_states]:
            if node.label == label:
                return node
        msg = f"no state {label!r}; states: {[n.label for n in self.states]}"
        raise KeyError(msg)

    def resources_for(self, stage: Stage) -> Resources:
        """The stage's resources after the first matching override."""
        for pattern, override in self.resources.items():
            if fnmatch.fnmatchcase(stage.kind, pattern):
                changes = {k: v for k, v in override.model_dump().items() if v is not None}
                return dataclasses.replace(stage.resources, **changes)
        return stage.resources

    def to_json(self) -> dict[str, Any]:
        """The plan's structure (labels and keys) for ``plan.json`` in run directories."""

        def ref(stage: Stage) -> dict[str, str]:
            return {"kind": stage.kind, "key": stage.key}

        def cells(items: Sequence[CellNode]) -> list[dict[str, Any]]:
            return [
                {"state": c.state, "task": c.task, "generate": ref(c.generate), "score": ref(c.score)} for c in items
            ]

        def states(items: Sequence[StateNode]) -> list[dict[str, Any]]:
            return [
                {
                    "label": n.label,
                    **ref(n.stage),
                    "own": list(n.own),
                    "seen": list(n.seen),
                    "segment": n.segment,
                    "in_matrix": n.in_matrix,
                }
                for n in items
            ]

        return {
            "name": self.name,
            "kind": self.kind,
            "models": list(self.models),
            "task_ids": list(self.task_ids),
            "matrix_tasks": list(self.matrix_tasks),
            "states": states(self.states),
            "extra_states": states(self.extra_states),
            "cells": cells(self.cells),
            "heldout_tasks": list(self.heldout_tasks),
            "heldout_states": list(self.heldout_states),
            "heldout": cells(self.heldout),
            "heldout_score_on": self.heldout_score_on,
            "heldout_clean_for": self.heldout_clean_for,
            "heldout_clean_details": dict(self.heldout_clean_details),
            "metrics": None if self.metrics is None else ref(self.metrics),
            "stages": [{"label": self.label(s), **ref(s)} for s in self.stages()],
        }


def _jsonable(data: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(json.dumps(dict(data), default=str))
    return out


def component_spec(component: ComponentSpec, registry: Registry[object], *, seed: int | None = None) -> dict[str, Any]:
    """Validate a component spec against its class and return it as JSON (``{"name": ..., **options}``)."""
    try:
        cls = registry.get(component.name)
    except RegistryError as exc:
        raise PlanError(str(exc)) from None
    options = component.options()
    config_cls = getattr(cls, "Config", None)
    if isinstance(config_cls, type) and issubclass(config_cls, BaseModel):
        if seed is not None and "seed" in config_cls.model_fields and "seed" not in options:
            options["seed"] = seed
        try:
            config_cls(**options)
        except ValidationError as exc:
            msg = f"invalid options for {registry.kind} {component.name!r}: {exc}"
            raise PlanError(msg) from None
    return _jsonable({"name": component.name, **options})


def model_spec(component: ComponentSpec) -> dict[str, Any]:
    """Resolve a model reference (an id, an id with overrides, or a family form) and validate it."""
    try:
        resolved = resolve_model({"name": component.name, **component.options()})
    except RegistryError as exc:
        raise PlanError(str(exc.args[0] if exc.args else exc)) from None
    return component_spec(ComponentSpec(**resolved), MLLMS)


def _code_version(registry: Registry[object], name: str) -> str | None:
    version = getattr(registry.get(name), "version", None)
    return None if version is None else str(version)


def _code_versions(spec: StateSpec) -> dict[str, str]:
    out: dict[str, str] = {}
    model_version = _code_version(MLLMS, str(spec.model["name"]))
    cl_version = _code_version(CL_METHODS, str(spec.cl_method["name"]))
    if model_version is not None:
        out["model"] = model_version
    if cl_version is not None:
        out["cl_method"] = cl_version
    return out


def _scorer_version(task_id: str) -> str:
    try:
        return str(get_task(task_id).scorer().version)
    except Exception as exc:
        msg = f"cannot build the scorer of {task_id!r}: {exc}"
        raise PlanError(msg) from exc


def _resolve(sequence: str | Sequence[str], what: str) -> list[str]:
    try:
        return resolve_sequence(sequence)
    except (RegistryError, KeyError, ValueError) as exc:
        msg = f"cannot resolve {what} {sequence!r}: {exc}"
        raise PlanError(msg) from None


class _EvalBuilder:
    """Shared construction of evaluation cells and the metrics stage."""

    def __init__(
        self, task_ids: Sequence[str], generation: Mapping[str, Any], batch_size: int, *, task_id_at_test: bool
    ) -> None:
        self.task_ids = tuple(task_ids)
        self.generation = dict(generation)
        self.batch_size = batch_size
        self.task_id_at_test = task_id_at_test
        self._scorers: dict[str, str] = {}

    def cell(self, node: StateNode, task: str) -> CellNode:
        index = self.task_ids.index(task) if task in self.task_ids else None
        label = f"{node.label}@{task}"
        generate = Stage(
            kind="eval.generate",
            fn=stage_fn(builtin.eval_generate),
            params={
                "state": node.spec.to_params(),
                "state_subdir": node.subdir,
                "task_id": task,
                "task_index": index,
                "task_id_at_test": self.task_id_at_test,
                "generation": self.generation,
                "batch_size": self.batch_size,
                "split": "test",
                "code_versions": _code_versions(node.spec),
            },
            inputs={"state": node.stage},
            version=builtin.GENERATE_VERSION,
            resources=DEFAULT_RESOURCES["eval.generate"],
            label=label,
        )
        if task not in self._scorers:
            self._scorers[task] = _scorer_version(task)
        score = Stage(
            kind="eval.score",
            fn=stage_fn(builtin.eval_score),
            params={"task_id": task, "split": "test", "scorer_version": self._scorers[task]},
            inputs={"answers": generate},
            version=builtin.SCORE_VERSION,
            resources=DEFAULT_RESOURCES["eval.score"],
            label=label,
        )
        return CellNode(state=node.label, task=task, generate=generate, score=score)

    @staticmethod
    def metrics(plan: Plan) -> Stage | None:
        if not plan.cells and not plan.heldout:
            return None
        inputs: dict[str, Stage] = {}
        cells: list[dict[str, str]] = []
        held: list[dict[str, str]] = []
        for i, cell in enumerate(plan.cells):
            inputs[f"m{i}"] = cell.score
            cells.append({"state": cell.state, "task": cell.task, "input": f"m{i}"})
        for i, cell in enumerate(plan.heldout):
            inputs[f"h{i}"] = cell.score
            held.append({"state": cell.state, "task": cell.task, "input": f"h{i}"})
        params: dict[str, Any] = {
            "tasks": list(plan.matrix_tasks),
            "states": [{"label": n.label, "own": list(n.own), "seen": list(n.seen)} for n in plan.states],
            "cells": cells,
            "heldout_tasks": list(plan.heldout_tasks),
            "heldout_states": list(plan.heldout_states),
            "heldout": held,
            "heldout_score_on": plan.heldout_score_on,
            "heldout_clean_for": plan.heldout_clean_for,
            "heldout_clean_details": dict(plan.heldout_clean_details),
        }
        return Stage(
            kind="metrics",
            fn=stage_fn(builtin.metrics),
            params=params,
            inputs=inputs,
            version=builtin.METRICS_VERSION,
            resources=DEFAULT_RESOURCES["metrics"],
            label="metrics",
        )


def heldout_clean_details(
    task_ids: Sequence[str], heldout_tasks: Sequence[str], score_on: HeldoutScore
) -> tuple[str | None, dict[str, str]]:
    """The benchmark the sequence trains on and, per held-out task, the score detail holding its clean-subset score."""
    benches = sorted({benchmark_of(t) for t in task_ids})
    clean = score_on is HeldoutScore.CLEAN
    if len(benches) != 1:
        if clean:
            msg = (
                f"eval.heldout.score_on: clean needs a sequence on one benchmark; this one mixes {', '.join(benches)} "
                "(the held-out scores hold a clean subset per training benchmark, not their union): use score_on: full"
            )
            raise PlanError(msg)
        return None, {}
    [bench] = benches
    details: dict[str, str] = {}
    missing: list[str] = []
    for task in heldout_tasks:
        try:
            detail = get_task(task).clean_detail(bench)
        except (RegistryError, KeyError) as exc:
            msg = f"cannot resolve held-out task {task!r}: {exc}"
            raise PlanError(msg) from None
        if detail is None:
            missing.append(task)
        else:
            details[task] = detail
    if clean and missing:
        msg = (
            f"eval.heldout.score_on: clean, but {', '.join(missing)} has no subset clean for {bench!r} (sets with "
            "clean subsets: MMBench and MMStar for ucit, coin, trigap): use score_on: full"
        )
        raise PlanError(msg)
    return (bench if details else None), details


def _bounds(cfg: ExperimentConfig, total: int) -> list[tuple[int, int]]:
    bounds: list[tuple[int, int]] = []
    pos = 0
    for j, seg in enumerate(cfg.segments):
        count = seg.tasks if seg.tasks is not None else total - pos
        if count < 0 or pos + count > total:
            msg = f"segment {j} would learn tasks {pos}..{pos + count - 1} but the sequence has {total} tasks"
            raise PlanError(msg)
        if count == 0 and j == 0:
            msg = "the first segment learns no task"
            raise PlanError(msg)
        bounds.append((pos, pos + count))
        pos += count
    if pos != total:
        msg = f"the segments learn {pos} of the sequence's {total} tasks"
        raise PlanError(msg)
    return bounds


def compile_experiment(cfg: ExperimentConfig, *, matrix_tasks: Sequence[str] | None = None) -> Plan:
    """Compile an experiment into its stage graph."""
    task_ids = tuple(_resolve(cfg.sequence, "sequence"))
    if not task_ids:
        msg = "the sequence has no task"
        raise PlanError(msg)
    bounds = _bounds(cfg, len(task_ids))
    labels: dict[str, str] = {}
    rows: list[StateNode] = []
    extra: list[StateNode] = []
    seg_states: list[dict[int, StateNode]] = []
    transfer = None
    transfer_spec: dict[str, Any] | None = None
    if cfg.transfer is not None and len(cfg.segments) > 1:
        transfer_spec = component_spec(cfg.transfer, TRANSFER_METHODS, seed=cfg.seed)
        try:
            transfer = build_transfer(transfer_spec)
        except ValidationError as exc:
            msg = f"invalid options for transfer method {cfg.transfer.name!r}: {exc}"
            raise PlanError(msg) from None

    def learn(
        spec: StateSpec,
        k: int,
        rows_source: dict[str, Any],
        prev: StateNode | None,
        label: str,
        *,
        extra_inputs: Mapping[str, Stage] | None = None,
    ) -> Stage:
        inputs: dict[str, Stage] = {} if prev is None else {"prev": prev.stage}
        inputs.update(extra_inputs or {})
        return Stage(
            kind="cl.learn",
            fn=stage_fn(builtin.cl_learn),
            params={
                "state": spec.to_params(),
                "task_index": k,
                "task_id": task_ids[k],
                "rows": rows_source,
                "init": "input" if prev is not None else "setup",
                "init_subdir": prev.subdir if prev is not None else STATE_SUBDIR,
                "seed": cfg.seed,
                "code_versions": _code_versions(spec),
            },
            inputs=inputs,
            version=builtin.LEARN_VERSION,
            resources=DEFAULT_RESOURCES["cl.learn"],
            label=label,
        )

    models: list[str] = []
    for j, seg in enumerate(cfg.segments):
        start, end = bounds[j]
        new_model = model_spec(seg.model)
        models.append(display_name(new_model))
        cl_spec = component_spec(seg.cl_method or cfg.cl_method, CL_METHODS, seed=cfg.seed)
        states: dict[int, StateNode] = {}
        prev: StateNode | None = None
        first_index = 0
        if j > 0:
            if transfer is None:
                msg = "a model replacement needs a transfer method"
                raise PlanError(msg)
            old = seg_states[j - 1]
            old_ids = task_ids[:start]
            old_spec = old[start - 1].spec
            bequests: list[Stage | None] = []
            try:
                for k in range(start):
                    bequest = transfer.on_task_end(
                        TaskEndContext(
                            task_index=k,
                            task_id=task_ids[k],
                            old_model=old_spec.model,
                            old_state=old[k].stage,
                            cl_method=old_spec.cl_method,
                            task_ids=task_ids,
                            first_index=old[k].spec.first_index,
                        )
                    )
                    if bequest is not None:
                        labels.setdefault(bequest.key, bequest.label or f"{j - 1}:bequest:{task_ids[k]}")
                    bequests.append(bequest)
                swap = transfer.at_swap(
                    SwapContext(
                        old_task_ids=old_ids,
                        bequests=bequests,
                        old_final_state=old[start - 1].stage,
                        new_model=new_model,
                        cl_method=cl_spec,
                    )
                )
            except ValueError as exc:
                msg = f"transfer method {transfer.registry_name!r} into segment {j}: {exc}"
                raise PlanError(msg) from exc
            labels.setdefault(swap.key, swap.label or f"{j}:transfer")
            if transfer.output == SwapOutput.ROWS:
                spec = StateSpec(model=new_model, cl_method=cl_spec, task_ids=task_ids, first_index=0)
                for k in range(start):
                    label = f"{j}:swap" if k == start - 1 else f"{j}:inherit:{task_ids[k]}"
                    source = {
                        "source": "input",
                        "task_id": task_ids[k],
                        "split": "train",
                        "input": "rows",
                        "file": f"rows/{k}.jsonl",
                    }
                    stage = learn(spec, k, source, prev, label, extra_inputs={"rows": swap})
                    node = StateNode(
                        label=label,
                        stage=stage,
                        spec=spec,
                        own=old_ids if k == start - 1 else (task_ids[k],),
                        seen=task_ids[: k + 1],
                        segment=j,
                        in_matrix=k == start - 1,
                    )
                    (rows if node.in_matrix else extra).append(node)
                    labels[stage.key] = label
                    states[k] = node
                    prev = node
            else:
                first_index = start
                spec = StateSpec(model=new_model, cl_method=cl_spec, task_ids=task_ids, first_index=first_index)
                node = StateNode(
                    label=f"{j}:swap", stage=swap, spec=spec, own=old_ids, seen=old_ids, segment=j, in_matrix=True
                )
                labels[swap.key] = node.label
                rows.append(node)
                states.update(dict.fromkeys(range(start), node))
                prev = node
        spec = StateSpec(model=new_model, cl_method=cl_spec, task_ids=task_ids, first_index=first_index)
        for k in range(start, end):
            label = f"{j}:after:{task_ids[k]}"
            source = {"source": "benchmark", "task_id": task_ids[k], "split": "train"}
            stage = learn(spec, k, source, prev, label)
            node = StateNode(label=label, stage=stage, spec=spec, own=(task_ids[k],), seen=task_ids[: k + 1], segment=j)
            labels[stage.key] = label
            rows.append(node)
            states[k] = node
            prev = node
        seg_states.append(states)

    columns = tuple(task_ids) if matrix_tasks is None else tuple(t for t in task_ids if t in set(matrix_tasks))
    plan = Plan(
        name=cfg.name,
        kind="experiment",
        task_ids=task_ids,
        matrix_tasks=columns,
        states=rows,
        extra_states=extra,
        labels=labels,
        resources=dict(cfg.resources),
        models=tuple(models),
    )
    builder = _EvalBuilder(
        task_ids,
        cfg.eval.generation.model_dump(mode="json"),
        cfg.eval.batch_size,
        task_id_at_test=cfg.eval.task_id_at_test,
    )
    by_label = {node.label: node for node in [*rows, *extra]}
    for state_label, task in select_cells([n.row for n in rows], columns, cfg.eval.cells):
        cell = builder.cell(by_label[state_label], task)
        plan.cells.append(cell)
        labels.setdefault(cell.generate.key, cell.generate.label)
        labels.setdefault(cell.score.key, cell.score.label)
    if cfg.eval.heldout.sets:
        plan.heldout_tasks = tuple(_resolve(cfg.eval.heldout.sets, "held-out sets"))
        try:
            plan.heldout_states = tuple(resolve_at(cfg.eval.heldout.at, [n.row for n in rows], known=by_label))
        except ValueError as exc:
            raise PlanError(str(exc)) from None
        for state_label in plan.heldout_states:
            for task in plan.heldout_tasks:
                cell = builder.cell(by_label[state_label], task)
                plan.heldout.append(cell)
                labels.setdefault(cell.generate.key, cell.generate.label)
                labels.setdefault(cell.score.key, cell.score.label)
        plan.heldout_score_on = cfg.eval.heldout.score_on.value
        plan.heldout_clean_for, plan.heldout_clean_details = heldout_clean_details(
            task_ids, plan.heldout_tasks, cfg.eval.heldout.score_on
        )
    plan.metrics = builder.metrics(plan)
    if plan.metrics is not None:
        labels[plan.metrics.key] = "metrics"
    return plan
