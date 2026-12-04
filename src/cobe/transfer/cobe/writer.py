"""The question writer: its training rows, the questions it writes, and the question gate (CPU parts)."""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from cobe.data.rows import Row, Turn
from cobe.transfer.cobe.retrieval.embed import pool_image_path

WRITER_PROMPT = "Write a question about this image."
OPTION = re.compile(r"^\s*([A-Z]|\d{1,2})[.)]\s+\S", re.MULTILINE)


def options_of(question: str) -> list[str]:
    """Option labels listed in a question, if they form a run A, B, C... or 0, 1, 2... (or 1, 2, 3...); else []."""
    found = OPTION.findall(question)
    if len(found) < 2:
        return []
    if found[0].isalpha():
        expected = [chr(ord("A") + i) for i in range(len(found))]
    else:
        expected = [str(int(found[0]) + i) for i in range(len(found))] if found[0] in ("0", "1") else []
    return found if found == expected else []


def writer_question(row: Row) -> str:
    """The question text a writer learns to write for a training row (image placeholder removed, stripped)."""
    return row.question.replace("<image>", "").strip()


def writer_rows(rows: Sequence[Row], n: int, seed: str, task_id: str, prompt: str = WRITER_PROMPT) -> list[Row]:
    """Turn ``n`` seeded training rows of a task into (image -> question) rows."""
    eligible = [r for r in rows if r.image is not None and r.turns]
    random.Random(seed).shuffle(eligible)
    return [
        Row(uid=f"writer:{i}", task=task_id, image=r.image, turns=(Turn(prompt, writer_question(r)),))
        for i, r in enumerate(eligible[:n])
    ]


def questions_from_written(written: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """The writer's outputs -> the rows the old model answers (question = the written text)."""
    rows: list[dict[str, Any]] = []
    dropped = 0
    for r in written:
        q = str(r["answer"]).strip()
        if not q or r.get("truncated"):
            dropped += 1
            continue
        kept = {k: r[k] for k in ("id", "task", "key", "order", "image", "via", "label") if k in r}
        kept["question"] = q
        rows.append(kept)
    return rows, dropped


def check_questions(
    num_prompts: int,
    questions: Sequence[str],
    train_questions: Sequence[str],
    *,
    min_kept: float,
    min_fixed: float,
    min_options_ratio: float,
    options_task_share: float,
    min_distinct: float,
) -> dict[str, Any]:
    """The question gate of one task."""
    train = Counter(train_questions)
    train_opts = sum(bool(options_of(q)) for q in train_questions) / len(train_questions)
    qs = list(questions)
    st: dict[str, Any] = {
        "prompts": num_prompts,
        "questions": len(qs),
        "kept_share": round(len(qs) / max(num_prompts, 1), 4),
        "distinct_share": round(len(set(qs)) / max(len(qs), 1), 4),
        "train_options_share": round(train_opts, 4),
        "options_share": round(sum(bool(options_of(q)) for q in qs) / max(len(qs), 1), 4),
        "fails": [],
    }
    if st["kept_share"] < min_kept:
        st["fails"].append(f"kept {st['kept_share']} < {min_kept}")
    if len(train) == 1:
        st["kind"] = "fixed"
        fixed = next(iter(train))
        st["fixed_share"] = round(sum(q == fixed for q in qs) / max(len(qs), 1), 4)
        st["other_examples"] = [q[:200] for q, _ in Counter(q for q in qs if q not in train).most_common(5)]
        if st["fixed_share"] < min_fixed:
            st["fails"].append(f"fixed question on {st['fixed_share']} < {min_fixed}")
        return st
    st["kind"] = "options" if train_opts >= options_task_share else "free"
    if st["kind"] == "options" and st["options_share"] < min_options_ratio * train_opts:
        st["fails"].append(f"options on {st['options_share']} < {min_options_ratio} x {train_opts:.3f}")
    st["train_distinct_share"] = round(len(train) / len(train_questions), 4)
    bar = min(min_distinct, st["train_distinct_share"])
    st["min_distinct_used"] = bar
    if st["distinct_share"] < bar:
        st["fails"].append(f"distinct {st['distinct_share']} < {bar}")
    st["examples"] = [q[:300] for q in qs[:: max(1, len(qs) // 5)][:5]]
    return st


def prompt_rows(selection: Sequence[Mapping[str, Any]], task_index: int, images_root: Path) -> list[dict[str, Any]]:
    """One writer prompt per selected pool image."""
    return [
        {
            "id": f"cap:{task_index}:{r['key']}",
            "task": int(task_index),
            "key": int(r["key"]),
            "order": int(r["order"]),
            "image": str(pool_image_path(images_root, int(r["key"]))),
            "question": WRITER_PROMPT,
            "via": r.get("via"),
            "label": r.get("label"),
        }
        for r in selection
    ]
