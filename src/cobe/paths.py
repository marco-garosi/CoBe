"""Portable checkpoint ids and the local directories each machine keeps them in."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

CHECKPOINTS_ENV = "COBE_CHECKPOINTS"

_cache: dict[tuple[str, int], dict[str, str]] = {}


def _expand(value: str, base: Path) -> str:
    path = Path(os.path.expandvars(value)).expanduser()
    return str(path if path.is_absolute() else (base / path).resolve())


def load_checkpoint_map(path: Path) -> dict[str, str]:
    """Read a checkpoint map (re-read only when the file changes)."""
    path = path.expanduser().resolve()
    if not path.is_file():
        msg = f"checkpoint map not found: {path} (from ${CHECKPOINTS_ENV})"
        raise FileNotFoundError(msg)
    stamp = (str(path), path.stat().st_mtime_ns)
    cached = _cache.get(stamp)
    if cached is not None:
        return cached
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, Mapping) or not all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
        msg = f"{path} must map checkpoint ids to directory strings"
        raise ValueError(msg)
    mapping = {key.rstrip("/"): _expand(value, path.parent) for key, value in data.items()}
    _cache[stamp] = mapping
    return mapping


def checkpoint_map() -> dict[str, str]:
    """The map named by ``$COBE_CHECKPOINTS`` (empty when the variable is unset or empty)."""
    name = os.environ.get(CHECKPOINTS_ENV, "").strip()
    if not name:
        return {}
    return load_checkpoint_map(Path(name))


def resolve_checkpoint(name: str) -> str:
    """The local directory of a checkpoint id on this machine, or the id itself when it is not mapped."""
    target = checkpoint_map().get(name.rstrip("/"))
    if target is None:
        return name
    if not Path(target).exists():
        logger.warning("checkpoint %s maps to %s, which does not exist", name, target)
    else:
        logger.debug("checkpoint %s -> %s", name, target)
    return target
