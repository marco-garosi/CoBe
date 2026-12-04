"""The stored memory: a seeded draw of real training rows per old task, kept when the task's data is still present."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from cobe.data.rows import Row

DRAWS = {"A": 20260924, "B": 20261001, "C": 20261101}


def eligible_rows(train: Sequence[Row], test: Sequence[Row]) -> list[int]:
    """Indices of training rows with an image, a question and an answer, whose image no test row uses."""
    test_images = {str(r.image) for r in test if r.image is not None}
    out = []
    for i, row in enumerate(train):
        if row.image is None or str(row.image) in test_images:
            continue
        if row.question.strip() and str(row.turns[0].assistant).strip():
            out.append(i)
    return out


def ordered(indices: Sequence[int], seed: int, task_index: int, length: int) -> list[int]:
    """The draw's order: the eligible indices shuffled with ``random.Random(seed + task_index)``, first ``length``."""
    order = list(indices)
    random.Random(int(seed) + int(task_index)).shuffle(order)
    return order[:length]


def draw(
    train: Sequence[Row], test: Sequence[Row], *, task_index: int, task_id: str, size: int, seed: int
) -> list[dict[str, Any]]:
    """The stored rows of one task."""
    pool = eligible_rows(train, test)
    if len(pool) < size:
        msg = f"{task_id}: only {len(pool)} eligible rows for a draw of {size}"
        raise ValueError(msg)
    out = []
    for shot, i in enumerate(ordered(pool, seed, task_index, size)):
        row = train[i]
        extra = {"n_turns": len(row.turns)} if len(row.turns) > 1 else {}
        out.append(
            extra
            | {
                "id": f"mem:{task_index}:{shot}",
                "task": int(task_index),
                "task_id": task_id,
                "shot": shot,
                "image": str(row.image),
                "question": row.question,
                "answer": str(row.turns[0].assistant),
                "source_question_id": str(row.meta.get("source_id", row.uid)),
            }
        )
    return out


def by_task(stored: Sequence[Mapping[str, Any]], task_index: int) -> list[Mapping[str, Any]]:
    """One task's stored rows, by shot."""
    return sorted((r for r in stored if int(r["task"]) == int(task_index)), key=lambda r: int(r["shot"]))
