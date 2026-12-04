"""Continual-learning metrics from the (state x task) score matrix."""

from __future__ import annotations

import io
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from statistics import fmean
from typing import Any

from cobe.eval.cells import StateRow

HELDOUT_SCORES = ("full", "clean")


def benchmark_of(task_id: str) -> str:
    """The benchmark part of a global task id."""
    return task_id.partition("/")[0]


def _mean(values: Sequence[float]) -> float | None:
    return fmean(values) if values else None


def _benchmark_means(tasks: Sequence[str], values: Sequence[float | None]) -> dict[str, float]:
    groups: dict[str, list[float]] = {}
    for task, value in zip(tasks, values, strict=True):
        if value is not None:
            groups.setdefault(benchmark_of(task), []).append(value)
    return {bench: fmean(vals) for bench, vals in groups.items()}


@dataclass
class MatrixMetrics:
    """The matrix and the metrics derived from it (JSON form written to ``matrix.json``)."""

    tasks: list[str]
    states: list[str]
    values: list[list[float | None]]
    final_average: float | None = None
    final_complete: bool = False
    bwt: float | None = None
    bwt_tasks: list[str] = field(default_factory=list)
    seen_average: list[float | None] = field(default_factory=list)
    benchmark_means: dict[str, float] = field(default_factory=dict)
    heldout_tasks: list[str] = field(default_factory=list)
    heldout_states: list[str] = field(default_factory=list)
    heldout: list[list[float | None]] = field(default_factory=list)
    heldout_benchmark_means: dict[str, dict[str, float]] = field(default_factory=dict)
    heldout_average: list[float | None] = field(default_factory=list)
    heldout_score_on: str = "full"
    heldout_clean_for: str | None = None
    heldout_full: list[list[float | None]] = field(default_factory=list)
    heldout_clean: list[list[float | None]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return asdict(self)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> MatrixMetrics:
        """Inverse of :meth:`to_json` (also reads files written before a field existed: it keeps its default)."""
        return cls(**dict(data))

    def heldout_label(self) -> str:
        """What the held-out table reports, in words (``"all questions"``, ``"clean subsets for ucit"``)."""
        if self.heldout_score_on == "clean":
            return f"clean subsets for {self.heldout_clean_for}"
        return "all questions"

    def to_csv(self) -> str:
        """The matrix as CSV (``state`` column, then one column per task; empty = not evaluated)."""
        out = io.StringIO()
        out.write(",".join(["state", *self.tasks]) + "\n")
        for label, row in zip(self.states, self.values, strict=True):
            cells = ["" if v is None else f"{v:.4f}" for v in row]
            out.write(",".join([label, *cells]) + "\n")
        return out.getvalue()


def compute_metrics(
    states: Sequence[StateRow],
    tasks: Sequence[str],
    scores: Mapping[tuple[str, str], float],
    *,
    heldout_states: Sequence[str] = (),
    heldout_tasks: Sequence[str] = (),
    heldout_scores: Mapping[tuple[str, str], float] | None = None,
    heldout_clean_scores: Mapping[tuple[str, str], float] | None = None,
    heldout_score_on: str = "full",
    heldout_clean_for: str | None = None,
) -> MatrixMetrics:
    """Build the matrix and its metrics."""
    if heldout_score_on not in HELDOUT_SCORES:
        msg = f"heldout_score_on must be one of {HELDOUT_SCORES}, got {heldout_score_on!r}"
        raise ValueError(msg)
    labels = [s.label for s in states]
    values = [[scores.get((label, task)) for task in tasks] for label in labels]
    metrics = MatrixMetrics(tasks=list(tasks), states=labels, values=values)
    if labels:
        last = values[-1]
        present = [v for v in last if v is not None]
        metrics.final_average = _mean(present)
        metrics.final_complete = bool(tasks) and len(present) == len(tasks)
        metrics.benchmark_means = _benchmark_means(tasks, last)

        diffs: list[float] = []
        for task in tasks:
            first = next((i for i, s in enumerate(states) if task in s.own), None)
            if first is None or first == len(states) - 1:
                continue
            diagonal = scores.get((labels[first], task))
            final = scores.get((labels[-1], task))
            if diagonal is not None and final is not None:
                diffs.append(final - diagonal)
                metrics.bwt_tasks.append(task)
        metrics.bwt = _mean(diffs)

        for state in states:
            seen = [scores.get((state.label, t)) for t in state.seen if t in tasks]
            complete = bool(seen) and all(v is not None for v in seen)
            metrics.seen_average.append(fmean(v for v in seen if v is not None) if complete else None)

    full = heldout_scores or {}
    clean = heldout_clean_scores or {}
    metrics.heldout_states = list(heldout_states)
    metrics.heldout_tasks = list(heldout_tasks)
    metrics.heldout_score_on = heldout_score_on
    metrics.heldout_clean_for = heldout_clean_for
    metrics.heldout_full = [[full.get((s, t)) for t in heldout_tasks] for s in heldout_states]
    metrics.heldout_clean = [[clean.get((s, t)) for t in heldout_tasks] for s in heldout_states]
    reported = metrics.heldout_clean if heldout_score_on == "clean" else metrics.heldout_full
    metrics.heldout = [list(row) for row in reported]
    for held_state, row in zip(heldout_states, metrics.heldout, strict=True):
        means = _benchmark_means(heldout_tasks, row)
        metrics.heldout_benchmark_means[held_state] = means
        complete = bool(row) and all(v is not None for v in row)
        metrics.heldout_average.append(fmean(means.values()) if complete else None)
    return metrics


def format_value(value: float | None, digits: int = 2) -> str:
    """Format a score for tables (``"-"`` when missing)."""
    return "-" if value is None else f"{value:.{digits}f}"
