"""Content-addressed cache of stage outputs."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import logging
import os
import time
from collections.abc import Iterator, Mapping
from pathlib import Path

from typing import Any, Protocol

from cobe.runner.provenance import provenance
from cobe.runner.stage import EXTERNAL_KIND
from cobe.typing import JSON

logger = logging.getLogger(__name__)

RECORD_NAME = "stage.json"


class CacheError(RuntimeError):
    """Raised for inconsistent cache operations (publishing over a finished output, locked stages)."""


class StageRef(Protocol):
    """What the cache needs to locate a stage: its kind, key and (for external stages) parameters."""

    @property
    def kind(self) -> str:
        """Stage kind."""
        ...

    @property
    def key(self) -> str:
        """Content key."""
        ...

    @property
    def params(self) -> Mapping[str, JSON]:
        """Parameters (``path`` of an external stage)."""
        ...


def write_json(path: Path, data: Any) -> None:
    """Write JSON atomically (temporary file in the same directory, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    """Read a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


class Cache:
    """The stage-output cache rooted at a directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()

    def __repr__(self) -> str:
        return f"Cache({str(self.root)!r})"

    def dir(self, ref: StageRef) -> Path:
        """Final output directory of a stage (an external stage's own directory)."""
        if ref.kind == EXTERNAL_KIND:
            return Path(str(ref.params["path"]))
        return self.root / ref.kind / ref.key

    def partial_dir(self, ref: StageRef) -> Path:
        """Directory a running stage writes into (kept across attempts for resuming)."""
        return self.root / ref.kind / f"{ref.key}.partial"

    def _side_file(self, ref: StageRef, suffix: str) -> Path:
        return self.root / ref.kind / f"{ref.key}.{suffix}"

    def is_done(self, ref: StageRef) -> bool:
        """True if the stage's output is published (external stages: if their directory exists)."""
        if ref.kind == EXTERNAL_KIND:
            return self.dir(ref).exists()
        return (self.dir(ref) / RECORD_NAME).is_file()

    def record(self, ref: StageRef) -> dict[str, Any] | None:
        """The ``stage.json`` of a finished stage, ``None`` if not done."""
        path = self.dir(ref) / RECORD_NAME
        if not path.is_file():
            return None
        data: dict[str, Any] = read_json(path)
        return data

    @contextlib.contextmanager
    def lock(self, ref: StageRef, timeout: float | None = None) -> Iterator[None]:
        """Hold the stage's lock (an advisory ``flock`` on ``<kind>/<key>.lock``)."""
        path = self._side_file(ref, "lock")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            deadline = None if timeout is None else time.monotonic() + timeout
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EAGAIN, errno.EACCES):
                        raise
                    if deadline is not None and time.monotonic() >= deadline:
                        msg = f"stage {ref.kind}/{ref.key} is locked by another process"
                        raise CacheError(msg) from None
                    time.sleep(0.5)
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode())
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def publish(self, ref: StageRef, record: Mapping[str, Any]) -> Path:
        """Write ``stage.json`` into the partial directory and move it to its final place."""
        final = self.dir(ref)
        partial = self.partial_dir(ref)
        if self.is_done(ref):
            msg = f"stage {ref.kind}/{ref.key} is already published at {final}"
            raise CacheError(msg)
        if final.exists():
            aside = final.with_name(f"{final.name}.stale-{int(time.time())}")
            logger.warning("moving incomplete output %s aside to %s", final, aside)
            final.rename(aside)
        write_json(partial / RECORD_NAME, dict(record))
        partial.rename(final)
        return final


def stage_record(
    ref: StageRef,
    *,
    label: str,
    fn: str,
    version: str,
    inputs: Mapping[str, str],
    started: str,
    resources: Mapping[str, Any] | None = None,
    imported_from: str | None = None,
) -> dict[str, Any]:
    """Build the ``stage.json`` record of a stage finished now."""
    return {
        "kind": ref.kind,
        "key": ref.key,
        "label": label,
        "fn": fn,
        "version": version,
        "params": dict(ref.params),
        "inputs": dict(inputs),
        "resources": dict(resources or {}),
        "provenance": provenance(started, imported_from=imported_from),
    }
