"""Rows from PRISM's instruction files (UCIT, and the same layout for other PRISM benchmarks)."""

from __future__ import annotations

import posixpath
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cobe.data.rows import Row, Turn
from cobe.typing import JSON

IMAGE_TAG = "<image>"


def clean_question(text: str) -> str:
    """Remove every ``"<image>"`` tag from a user message, then strip surrounding whitespace."""
    return text.replace(IMAGE_TAG, "").strip()


def conversation_turns(conversations: Sequence[Mapping[str, Any]]) -> tuple[Turn, ...]:
    """Turn a LLaVA conversation into (user, assistant) turns."""
    conv = list(conversations)
    if conv and conv[0]["from"] != "human":
        conv = conv[1:]
    roles = [str(c["from"]) for c in conv]
    if not conv or len(conv) % 2 or any(role != ("human", "gpt")[i % 2] for i, role in enumerate(roles)):
        msg = f"not a human/gpt alternation: {[str(c['from']) for c in conversations]}"
        raise ValueError(msg)
    return tuple(Turn(clean_question(str(conv[i]["value"])), str(conv[i + 1]["value"])) for i in range(0, len(conv), 2))


def source_id(record: Mapping[str, Any]) -> str:
    """The record's own id: ``"id"`` if present, else ``"question_id"``."""
    for key in ("id", "question_id"):
        if key in record and record[key] is not None:
            return str(record[key])
    msg = f"record has no 'id' or 'question_id': {sorted(record)}"
    raise KeyError(msg)


def image_path(record: Mapping[str, Any], images: Path) -> Path | None:
    """The absolute image path of a record (``None`` for a text-only record)."""
    rel = record.get("image")
    if not rel:
        return None
    return images / str(rel)


def train_rows(records: Sequence[Mapping[str, Any]], task: str, images: Path) -> list[Row]:
    """Convert training records to rows, in file order."""
    root = images.absolute()
    seen: dict[str, int] = {}
    rows: list[Row] = []
    for record in records:
        sid = source_id(record)
        k = seen.get(sid, 0)
        seen[sid] = k + 1
        uid = sid if k == 0 else f"{sid}#{k}"
        meta: dict[str, JSON] = {"source_id": sid}
        rows.append(
            Row(
                uid=uid,
                task=task,
                image=image_path(record, root),
                turns=conversation_turns(record["conversations"]),
                meta=meta,
            )
        )
    return rows


def to_test_row(record: Mapping[str, Any], task: str, images: Path, meta: Mapping[str, JSON] | None = None) -> Row:
    return Row(
        uid=str(record["question_id"]),
        task=task,
        image=image_path(record, images),
        turns=(Turn(clean_question(str(record["text"])), str(record.get("answer", ""))),),
        meta=dict(meta or {}),
    )


def coco_references(annotation: Mapping[str, Any], question_ids: Sequence[str]) -> list[tuple[int, list[str]]]:
    """Map test questions to their COCO-style caption references, as PRISM's caption scorer does."""
    file_to_id: dict[str, int] = {}
    for image in annotation.get("images", []):
        iid = int(image["id"])
        name = str(image.get("file_name") or "")
        base = posixpath.basename(name)
        stem = posixpath.splitext(base)[0]
        file_to_id[name] = iid
        file_to_id[base] = iid
        file_to_id[stem] = iid
        if "_" in stem:
            file_to_id[stem.split("_")[-1]] = iid
    captions: dict[int, list[str]] = {}
    for ann in annotation["annotations"]:
        captions.setdefault(int(ann["image_id"]), []).append(str(ann["caption"]))
    out: list[tuple[int, list[str]]] = []
    for position, qid in enumerate(question_ids, start=1):
        key = str(qid).strip()
        image_id = position
        if key:
            for candidate in (key, key + ".jpg", key + ".png", key + ".jpeg"):
                if candidate in file_to_id:
                    image_id = file_to_id[candidate]
                    break
        out.append((image_id, captions.get(image_id, [])))
    return out
