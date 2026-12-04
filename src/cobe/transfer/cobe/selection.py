"""Which pool images a task's bequest asks the old model about."""

from __future__ import annotations

import random

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from typing import Any, Literal
import numpy as np
from jaxtyping import Float, Int

Item = dict[str, Any]


def closed_set_share(answers: Sequence[str], seed: int = 0) -> tuple[float, int]:
    """Share of new distinct answers the second half of the shuffled answers adds, and the distinct answer count."""
    shuffled = list(answers)
    random.Random(seed).shuffle(shuffled)
    first, second = set(shuffled[: len(shuffled) // 2]), set(shuffled[len(shuffled) // 2 :])
    return len(second - first) / max(len(first), 1), len(first | second)


def image_candidates(
    paths: Sequence[str],
    pool_keys: Int[np.ndarray, "n k"],
    cos: Float[np.ndarray, "n k"],
    *,
    t: float,
    cap: int,
    rule: Literal["rank", "radius"] = "rank",
    s_self: Float[np.ndarray, " n"] | None = None,
) -> tuple[list[list[Item]], set[int]]:
    """Each training image's candidate pool images (at most ``cap``) and the set of near-copy pool keys."""
    cos32 = cos.astype(np.float32)
    copies = set(pool_keys[cos32 > t].tolist())
    if rule == "rank":
        cand = cos32 <= t
    else:
        if s_self is None:
            msg = "the radius rule needs s_self"
            raise ValueError(msg)
        cand = (cos32 >= s_self[:, None]) & (cos32 <= t)
    per_image: list[list[Item]] = []
    for i, path in enumerate(paths):
        js = [j for j in np.flatnonzero(cand[i]) if int(pool_keys[i, j]) not in copies][:cap]
        per_image.append(
            [
                {"key": int(pool_keys[i, j]), "via": "image", "src": str(path), "cos": round(float(cos32[i, j]), 4)}
                for j in js
            ]
        )
    return per_image, copies


def round_robin(lists: Sequence[Sequence[Item]], rng: random.Random) -> list[Item]:
    """Merge per-source candidate lists: every source's 1st, then every 2nd, ...; seeded order within a rank."""
    out: list[Item] = []
    seen: set[int] = set()
    for r in range(max((len(v) for v in lists), default=0)):
        layer = [v[r] for v in lists if r < len(v)]
        rng.shuffle(layer)
        for item in layer:
            if item["key"] not in seen:
                seen.add(item["key"])
                out.append(item)
    return out


def interleave(queues: Mapping[str, Sequence[Item]], weights: Mapping[str, int], n: int, k_min: int) -> list[Item]:
    """Take from per-label queues: first ``max(k_min, share)`` of each label, then the remainder in proportion."""
    total = sum(weights.values())
    out: list[Item] = []
    seen: set[int] = set()
    pos = dict.fromkeys(queues, 0)

    def take(label: str, m: int) -> None:
        queue = queues[label]
        while m > 0 and pos[label] < len(queue):
            item = queue[pos[label]]
            pos[label] += 1
            if item["key"] not in seen:
                seen.add(item["key"])
                out.append(item)
                m -= 1

    for label in queues:
        take(label, max(k_min, round(n * weights[label] / total)))
    while len(out) < n and any(pos[label] < len(queues[label]) for label in queues):
        for label in sorted(queues, key=lambda x: -weights[x]):
            take(label, 1)
    return out[:n]


@dataclass
class TaskData:
    """What the selection needs from a task's training data."""

    name: str
    closed_set: bool
    label_rows: Mapping[str, int] = field(default_factory=dict)
    label_images: Mapping[str, Sequence[str]] = field(default_factory=dict)


@dataclass
class Coverage:
    """A task's coverage: its distinct training images and their pool neighbours."""

    paths: Sequence[str]
    pool_keys: Int[np.ndarray, "n k"]
    cos: Float[np.ndarray, "n k"]
    s_self: Float[np.ndarray, " n"] | None = None


def select_task(
    task: TaskData,
    coverage: Coverage,
    *,
    t: float,
    per_image: int,
    rule: Literal["rank", "radius"],
    k_min: int,
    max_images: int,
    seed: int,
) -> tuple[list[Item], dict[str, Any]]:
    """Select a task's bequest images."""
    rng = random.Random(f"{seed}:{task.name}")
    per_image_items, copies = image_candidates(
        coverage.paths, coverage.pool_keys, coverage.cos, t=t, cap=per_image, rule=rule, s_self=coverage.s_self
    )
    summary: dict[str, Any] = {
        "training_images": len(coverage.paths),
        "near_copy_pool_images": len(copies),
        "images_with_candidates": int(sum(bool(v) for v in per_image_items)),
        "closed_set": bool(task.closed_set),
    }
    if task.closed_set:
        index = {p: i for i, p in enumerate(coverage.paths)}
        queues: dict[str, list[Item]] = {}
        for lab in task.label_rows:
            sources = [
                [dict(it) for it in per_image_items[index[p]]]
                for p in sorted(task.label_images.get(lab, ()))
                if p in index
            ]
            queue = round_robin(sources, rng)
            for item in queue:
                item["label"] = lab
            queues[lab] = queue
        ordered = interleave(queues, task.label_rows, max_images, k_min)
        summary["labels"] = len(task.label_rows)
        summary["labels_below_k_min"] = int(sum(len(v) < k_min for v in queues.values()))
    else:
        ordered = round_robin(per_image_items, rng)[:max_images]
    for n, item in enumerate(ordered):
        item["order"] = n
    summary["selected"] = len(ordered)
    return ordered, summary
