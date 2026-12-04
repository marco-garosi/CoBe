"""Load experiment and evaluation YAML files."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ValidationError

from cobe.experiment import ExperimentConfig
from cobe.models.ids import resolve_model
from cobe.registry import RegistryError, model_ids
from cobe.runner.build import resolve_sequence

SEQUENCES_ENV = "COBE_SEQUENCES"

HASH_EXCLUDE = frozenset({"name", "tags", "cluster", "resources"})


class ConfigError(ValueError):
    """Raised for unreadable, inconsistent or invalid configuration files."""


def load_yaml(path: Path, _stack: tuple[Path, ...] = ()) -> DictConfig:
    """Load a YAML mapping with its ``base:`` includes merged in."""
    path = path.expanduser().resolve()
    if path in _stack:
        chain = " -> ".join(str(p) for p in (*_stack, path))
        msg = f"include cycle: {chain}"
        raise ConfigError(msg)
    if not path.is_file():
        msg = f"config file not found: {path}"
        raise ConfigError(msg)
    raw = OmegaConf.load(path)
    if not isinstance(raw, DictConfig):
        msg = f"{path} must hold a mapping"
        raise ConfigError(msg)
    bases = raw.pop("base", None)
    if bases is None:
        return raw
    items = [bases] if isinstance(bases, str) else list(bases)
    parts = [load_yaml(path.parent / str(item), (*_stack, path)) for item in items]
    result = OmegaConf.merge(*parts, raw)
    if not isinstance(result, DictConfig):
        msg = f"{path}: includes did not merge into a mapping"
        raise ConfigError(msg)
    return result


def apply_overrides(cfg: DictConfig, overrides: Sequence[str]) -> DictConfig:
    """Apply ``key=value`` overrides (dotted keys, list indices as numbers, values parsed as YAML)."""
    for item in overrides:
        key, sep, text = item.partition("=")
        if not sep or not key.strip():
            msg = f"overrides look like 'key.sub=value', got {item!r}"
            raise ConfigError(msg)
        value = yaml.safe_load(text) if text.strip() else None
        try:
            OmegaConf.update(cfg, key.strip(), value, merge=isinstance(value, dict), force_add=True)
        except Exception as exc:
            msg = f"cannot apply override {item!r}: {exc}"
            raise ConfigError(msg) from None
    return cfg


def sequence_dirs(config_path: Path | None = None) -> list[Path]:
    """Directories searched for ``<name>.yaml`` sequence files, in order."""
    candidates = [Path(p) for p in os.environ.get(SEQUENCES_ENV, "").split(os.pathsep) if p]
    if config_path is not None:
        for parent in config_path.expanduser().resolve().parents:
            candidates.extend([parent / "sequences", parent / "configs" / "sequences"])
    candidates.append(Path.cwd() / "configs" / "sequences")
    seen: dict[Path, None] = {}
    for candidate in candidates:
        if candidate.is_dir():
            seen.setdefault(candidate.resolve(), None)
    return list(seen)


def _named(item: str, dirs: Sequence[Path]) -> list[str] | None:
    name, sl = item, None
    if item.endswith("]") and "[" in item:
        name, _, rest = item.partition("[")
        start, _, stop = rest[:-1].partition(":")
        sl = slice(int(start) if start else None, int(stop) if stop else None)
    for directory in dirs:
        path = directory / f"{name}.yaml"
        if path.is_file():
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            tasks = data.get("tasks") if isinstance(data, dict) else data
            if not isinstance(tasks, list) or not all(isinstance(t, str) for t in tasks):
                msg = f"{path} must hold a list of task ids (or a mapping with a 'tasks' list)"
                raise ConfigError(msg)
            return tasks[sl] if sl is not None else tasks
    return None


def resolve_task_list(spec: str | Sequence[str], dirs: Sequence[Path]) -> list[str]:
    """Expand a sequence spec into task ids (named sequences first, then benchmarks / slices / ids)."""
    items = [spec] if isinstance(spec, str) else list(spec)
    expanded: list[str] = []
    for item in items:
        named = _named(item, dirs) if "/" not in item else None
        expanded.extend(named if named is not None else [item])
    try:
        return resolve_sequence(expanded)
    except (RegistryError, KeyError, ValueError) as exc:
        msg = f"cannot resolve sequence {spec!r}: {exc}"
        raise ConfigError(msg) from None


def _names_no_model(value: object) -> bool:
    if value is None or (isinstance(value, str) and not value.strip()):
        return True
    return isinstance(value, dict) and not value.get("name")


def _model_holders(data: dict[str, Any], kind: str) -> list[tuple[str, dict[str, Any] | None]]:
    """``(where, mapping holding "model")`` for every model of the config (segments, or an eval config's model)."""
    segments = data.get("segments")
    if not isinstance(segments, list):
        return []
    return [(f"segment {j}", seg if isinstance(seg, dict) else None) for j, seg in enumerate(segments)]


def check_models(data: dict[str, Any], source: str) -> None:
    """Fail unless every segment (or an evaluation config) names its model."""
    for where, holder in _model_holders(data, str(data.get("kind", "experiment"))):
        if holder is None or _names_no_model(holder.get("model")):
            ids = ", ".join(sorted(model_ids())) or "none"
            msg = (
                f"{source}: {where} names no model; write `model: <model id>` (registered: {ids}) or "
                "`model: {name: <family>, checkpoint: <weights>}`"
            )
            raise ConfigError(msg)


def resolve_models(data: dict[str, Any], source: str) -> None:
    """Replace model ids by the family-form specs they stand for, in place (see :mod:`cobe.models.ids`)."""
    for where, holder in _model_holders(data, str(data.get("kind", "experiment"))):
        if holder is None:
            continue
        try:
            holder["model"] = resolve_model(holder["model"])
        except RegistryError as exc:
            msg = f"{source}: {where}: {exc.args[0] if exc.args else exc}"
            raise ConfigError(msg) from None


def _container(cfg: DictConfig) -> dict[str, Any]:
    data = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(data, dict):
        msg = "config must be a mapping"
        raise ConfigError(msg)
    return {str(k): v for k, v in data.items()}


def _model_mappings(cfg: DictConfig) -> None:
    """Write ``model: <id>`` as ``model: {name: <id>}`` (same meaning), so dotted overrides reach into it."""
    holders = list(cfg.get("segments") or [])
    for holder in holders:
        if isinstance(holder, DictConfig) and isinstance(holder.get("model"), str):
            holder["model"] = {"name": holder["model"]}


def load_raw(path: Path, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Load a config file with includes and overrides as a plain dict (no validation, sequences unresolved)."""
    cfg = load_yaml(path)
    _model_mappings(cfg)
    apply_overrides(cfg, overrides)
    return _container(cfg)


def _validate[M: BaseModel](cls: type[M], data: dict[str, Any], source: str) -> M:
    try:
        return cls.model_validate(data)
    except ValidationError as exc:
        msg = f"invalid {cls.__name__} in {source}:\n{exc}"
        raise ConfigError(msg) from None


def load_config(
    path: Path,
    overrides: Sequence[str] = (),
    *,
    resolve: bool = True,
    ) -> ExperimentConfig:
    """Load and validate an experiment or evaluation config."""
    data = load_raw(path, overrides)
    kind = data.get("kind", "experiment")
    check_models(data, str(path))
    if resolve:
        resolve_models(data, str(path))
    dirs = sequence_dirs(path)
    if resolve and "sequence" in data and data["sequence"] is not None:
        data["sequence"] = resolve_task_list(data["sequence"], dirs)
    if kind != "experiment":
        msg = f"{path}: unknown kind {kind!r}"
        raise ConfigError(msg)
    return _validate(ExperimentConfig, data, str(path))


def load_experiment(path: Path, overrides: Sequence[str] = (), *, resolve: bool = True) -> ExperimentConfig:
    """Load an experiment config (see :func:`load_config`)."""
    cfg = load_config(path, overrides, resolve=resolve)
    if not isinstance(cfg, ExperimentConfig):
        msg = f"{path} is an evaluation config, not an experiment"
        raise ConfigError(msg)
    return cfg


def config_dict(cfg: BaseModel) -> dict[str, Any]:
    """The config as plain JSON-compatible data (every field, defaults included)."""
    data: dict[str, Any] = cfg.model_dump(mode="json")
    return data


def dump_config(cfg: BaseModel) -> str:
    """Canonical YAML of a resolved config (field order of the schema, defaults written out)."""
    return yaml.safe_dump(config_dict(cfg), sort_keys=False, allow_unicode=True, width=120)


def config_hash(cfg: BaseModel, length: int = 12) -> str:
    """Stable hash of what a config computes."""
    data = cfg.model_dump(mode="json", exclude_defaults=True, exclude=set(HASH_EXCLUDE))
    blob = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:length]
