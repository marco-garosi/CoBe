"""The standard row every benchmark, method and model exchanges."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cobe.typing import JSON


@dataclass(frozen=True, slots=True)
class Turn:
    """One user message and the assistant's reply."""

    user: str
    assistant: str


@dataclass(frozen=True, slots=True)
class Row:
    """One example."""

    uid: str
    task: str
    image: Path | None
    turns: tuple[Turn, ...]
    meta: Mapping[str, JSON] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.turns:
            msg = f"row {self.uid!r} of {self.task!r} has no turns"
            raise ValueError(msg)

    @property
    def question(self) -> str:
        """The first user message."""
        return self.turns[0].user

    @property
    def answer(self) -> str:
        """The last assistant message."""
        return self.turns[-1].assistant

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict (inverse of :meth:`from_json`)."""
        return {
            "uid": self.uid,
            "task": self.task,
            "image": None if self.image is None else str(self.image),
            "turns": [[t.user, t.assistant] for t in self.turns],
            "meta": dict(self.meta),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Row:
        """Build a row from :meth:`to_json` output."""
        image = data.get("image")
        return cls(
            uid=str(data["uid"]),
            task=str(data["task"]),
            image=None if image is None else Path(image),
            turns=tuple(Turn(str(u), str(a)) for u, a in data["turns"]),
            meta=dict(data.get("meta", {})),
        )


@dataclass(frozen=True, slots=True)
class Prediction:
    """A model's answer to one test row."""

    uid: str
    text: str
    mean_logprob: float | None = None
    num_tokens: int | None = None
    truncated: bool = False


def write_jsonl(path: Path, items: Iterable[Mapping[str, Any]]) -> None:
    """Write one JSON object per line (atomic: write to a temporary file, then rename)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield the JSON objects of a JSON-lines file."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def save_rows(path: Path, rows: Sequence[Row]) -> None:
    """Save rows as JSON lines."""
    write_jsonl(path, (r.to_json() for r in rows))


def load_rows(path: Path) -> list[Row]:
    """Load rows saved by :func:`save_rows`."""
    return [Row.from_json(d) for d in read_jsonl(path)]
