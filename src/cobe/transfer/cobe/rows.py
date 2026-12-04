"""The new model's training rows at the swap, built from the bequests."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cobe.data.rows import Row, Turn
from cobe.transfer.cobe.selection import Item, interleave
from cobe.transfer.common.memory import DRAWS, eligible_rows, ordered


@dataclass(frozen=True)
class TaskBequest:
    """One old task's bequest as the swap reads it."""

    index: int
    task_id: str
    answers: Sequence[Mapping[str, Any]]
    closed_set: bool
    label_rows: Mapping[str, int]
    name: str = ""

    @property
    def seed_name(self) -> str:
        """The name in the per-task seeds."""
        return self.name or self.task_id


@dataclass(frozen=True)
class TaskMemorySource:
    """What one old task's stored rows are chosen from (its data, still present at the swap)."""

    train: Sequence[Row]
    test: Sequence[Row]
    paths: Sequence[str]
    candidates: Sequence[Sequence[Item]]


def filter_answers(answers: Sequence[Mapping[str, Any]]) -> tuple[list[Mapping[str, Any]], dict[str, float]]:
    """Keep answers at or above the mean confidence of their kind; return them in selection order and the taus."""
    taus = {
        kind: float(np.mean([a["conf"] for a in answers if a["kind"] == kind])) for kind in {a["kind"] for a in answers}
    }
    kept = sorted((a for a in answers if a["conf"] >= taus[a["kind"]]), key=lambda a: a["order"])
    return kept, taus


def split_evenly(total: int, n: int) -> list[int]:
    """``total`` split into ``n`` near-equal parts, the first ``total % n`` one larger."""
    return [total // n + (1 if i < total % n else 0) for i in range(n)]


def _slots(
    per_task: Sequence[int], available: Sequence[int], memory: Sequence[int], real_share: float, max_real_repeats: int
) -> tuple[list[int], list[int], int]:
    """Pool and real slots per task, with the deficit of short tasks moved to the others."""
    n_tasks = len(per_task)
    real = []
    pool = []
    for n, mem in zip(per_task, memory, strict=True):
        r = round(n * real_share)
        if max_real_repeats:
            r = min(r, mem * max_real_repeats)
        real.append(r)
        pool.append(n - r)
    deficit = sum(max(0, pool[i] - available[i]) for i in range(n_tasks))
    pool = [min(pool[i], available[i]) for i in range(n_tasks)]
    while deficit > 0:
        spare = [i for i in range(n_tasks) if available[i] > pool[i]]
        if not spare:
            break
        for i, extra in zip(spare, split_evenly(deficit, len(spare)), strict=True):
            add = min(extra, available[i] - pool[i])
            pool[i] += add
            deficit -= add
    unfilled = 0
    for i, extra in enumerate(split_evenly(deficit, n_tasks)):
        cap = memory[i] * max_real_repeats if max_real_repeats else extra + real[i]
        add = min(extra, max(0, cap - real[i]))
        real[i] += add
        unfilled += extra - add
    return pool, real, unfilled


def stored_row(task: TaskBequest, n: int, row: Row, train_index: int, anchor: bool) -> Row:
    """One stored real row: the training image with its first question and answer (``cap-mem:<index>:<n>``)."""
    return Row(
        uid=f"cap-mem:{task.index}:{n}",
        task=task.task_id,
        image=row.image,
        turns=(Turn(row.turns[0].user, row.turns[0].assistant),),
        meta={"task_index": task.index, "source": "real", "train_index": int(train_index), "anchor": bool(anchor)},
    )


def store_memory(
    tasks: Sequence[TaskBequest],
    sources: Sequence[TaskMemorySource],
    kept: Sequence[Sequence[Mapping[str, Any]]],
    *,
    budget: int,
    m0: int,
    k_min: int,
    seed: int,
    draw_seed: int = DRAWS["A"],
) -> tuple[list[list[Row]], dict[str, dict[str, Any]]]:
    """Each old task's stored real rows, in sequence order."""
    remaining = budget
    memory: list[list[Row]] = []
    record: dict[str, dict[str, Any]] = {}
    for i, (task, source, kept_answers) in enumerate(zip(tasks, sources, kept, strict=True)):
        rng = random.Random(f"{seed}:{task.seed_name}:memory")
        kept_keys = {int(x["key"]) for x in kept_answers}
        replaceable = {
            p
            for p, cands in zip(source.paths, source.candidates, strict=True)
            if sum(int(c["key"]) in kept_keys for c in cands) >= k_min
        }
        train = source.train
        elig = eligible_rows(train, source.test)
        anchors = ordered(elig, draw_seed, task.index, m0)
        share = remaining // (len(tasks) - i)
        chosen = list(anchors)
        seen_img = {str(train[j].image) for j in anchors}
        by_image: dict[str, list[int]] = defaultdict(list)
        for j in elig:
            by_image[str(train[j].image)].append(j)
        nonrepl = sorted(im for im in by_image if im not in replaceable and im not in seen_img)
        rng.shuffle(nonrepl)
        for im in nonrepl:
            if len(chosen) >= max(share, m0):
                break
            chosen.append(rng.choice(by_image[im]))
        remaining -= len(chosen)
        memory.append([stored_row(task, n, train[j], j, anchor=n < len(anchors)) for n, j in enumerate(chosen)])
        record[task.task_id] = {
            "training_images": len(source.paths),
            "replaceable_images": len(replaceable),
            "replaceable_share": round(len(replaceable) / max(len(source.paths), 1), 4),
            "non_replaceable_images": len(nonrepl),
            "share": share,
            "stored_rows": len(chosen),
        }
    return memory, record


def cycle(rows: Sequence[Row], n: int, rng: random.Random) -> list[Row]:
    """``n`` rows: the rows shuffled again on every pass (stored rows repeated)."""
    out: list[Row] = []
    while len(out) < n and rows:
        batch = list(rows)
        rng.shuffle(batch)
        out.extend(batch)
    return out[:n]


def bequest_row(task: TaskBequest, item: Mapping[str, Any]) -> Row:
    """One bequest training row: the pool image, the written question, the old model's answer."""
    return Row(
        uid=f"cap-pool:{task.index}:{item['key']}",
        task=task.task_id,
        image=Path(item["image"]),
        turns=(Turn(str(item["question"]), str(item["answer"])),),
        meta={
            "task_index": task.index,
            "source": "pool",
            "key": int(item["key"]),
            "conf": float(item["conf"]),
            "kind": str(item["kind"]),
        },
    )


def build_training_list(
    tasks: Sequence[TaskBequest],
    *,
    total: int,
    k_min: int,
    seed: int,
    confidence_filter: bool = True,
    label_balance: bool = True,
    max_real_repeats: int = 9,
    memory: Sequence[TaskMemorySource] | None = None,
    budget: int = 0,
    m0: int = 0,
    real_share: float = 0.0,
    stored_out: list[list[Row]] | None = None,
) -> tuple[list[Row], dict[str, Any]]:
    """The swap's training list (with stored real rows when ``memory`` is given)."""
    summary: dict[str, Any] = {"tasks": {}}
    pools: list[list[Mapping[str, Any]]] = []
    for task in tasks:
        answers = list(task.answers)
        kept, taus = filter_answers(answers) if answers else ([], {})
        if not confidence_filter:
            kept = sorted(answers, key=lambda a: a["order"])
        pools.append(kept)
        summary["tasks"][task.task_id] = {"pool_answers": len(answers), "tau": taus, "kept": len(kept)}
    stored: list[list[Row]] = [[] for _ in tasks]
    if memory is not None:
        stored, record = store_memory(tasks, memory, pools, budget=budget, m0=m0, k_min=k_min, seed=seed)
        for task in tasks:
            summary["tasks"][task.task_id].update(record[task.task_id])
        summary["stored_rows_total"] = sum(len(x) for x in stored)
    if stored_out is not None:
        stored_out.extend(stored)
    per_task = split_evenly(total, len(tasks))
    pool_slots, real_slots, unfilled = _slots(
        per_task, [len(p) for p in pools], [len(x) for x in stored], real_share, max_real_repeats
    )
    summary["rows_unfilled"] = unfilled
    rows: list[Row] = []
    for task, kept, n, r, mem in zip(tasks, pools, pool_slots, real_slots, stored, strict=True):
        if task.closed_set and label_balance:
            queues: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for x in kept:
                queues[str(x["answer"]).strip()].append(dict(x))
            labels = {lab: task.label_rows.get(lab, 0) for lab in queues if task.label_rows.get(lab, 0) > 0}
            picked: Sequence[Mapping[str, Any]] = (
                interleave({lab: queues[lab] for lab in labels}, labels, n, k_min) if labels else []
            )
        else:
            picked = kept[:n]
        task_rows = [bequest_row(task, x) for x in picked]
        real_rows = cycle(mem, r, random.Random(f"{seed}:{task.seed_name}:fit"))
        rows += task_rows + real_rows
        summary["tasks"][task.task_id].update(
            pool_rows=len(task_rows),
            real_slots=len(real_rows),
            real_repeats=round(len(real_rows) / max(len(mem), 1), 2),
        )
    random.Random(f"{seed}:order").shuffle(rows)
    summary["rows"] = len(rows)
    return rows, summary


def reference_record(row: Row, image_root: Path | None = None) -> dict[str, Any]:
    meta = dict(row.meta)
    image = None if row.image is None else str(row.image)
    if image is not None and image_root is not None and meta.get("source") == "real":
        image = str(Path(image).relative_to(image_root))
    return {
        "id": row.uid,
        "question_id": row.uid,
        "image": image,
        "conversations": [
            {"from": "human", "value": "<image>\n" + row.question},
            {"from": "gpt", "value": row.answer},
        ],
        "transfer_meta": {"task": meta.get("task_index"), **{k: v for k, v in meta.items() if k != "task_index"}},
    }


def from_reference_record(record: Mapping[str, Any], task_ids: Sequence[str]) -> Row:
    """Inverse of :func:`reference_record`: a reference training row as a :class:`Row` (``task_ids[index]`` = id)."""
    meta = dict(record.get("transfer_meta", {}))
    index = int(meta["task"])
    question = str(record["conversations"][0]["value"])
    question = question[len("<image>\n") :] if question.startswith("<image>\n") else question.replace("<image>", "")
    return Row(
        uid=str(record["id"]),
        task=task_ids[index],
        image=Path(record["image"]) if record.get("image") else None,
        turns=(Turn(question, str(record["conversations"][1]["value"])),),
        meta={"task_index": index, **{k: v for k, v in meta.items() if k != "task"}},
    )
