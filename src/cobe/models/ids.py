"""Model ids: how a model named in an experiment becomes the spec that builds it (and enters cache keys)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cobe.registry import MLLMS, ModelId, RegistryError, model_ids

TOKENIZER_OPTIONS = ("processor", "tokenizer")


def resolve_model(spec: str | Mapping[str, Any]) -> dict[str, Any]:
    """The family-form spec a model reference stands for."""
    data: dict[str, Any] = {"name": spec} if isinstance(spec, str) else dict(spec)
    if "name" not in data:
        msg = "a model spec needs a name (a model id or a family)"
        raise RegistryError(msg)
    name = str(data.pop("name"))
    entry = model_ids().get(name)
    if entry is None:
        if name not in MLLMS:
            ids = ", ".join(sorted(model_ids())) or "none"
            families = ", ".join(MLLMS.names()) or "none"
            msg = f"unknown model {name!r}; model ids: {ids}; families (with an explicit checkpoint): {families}"
            raise RegistryError(msg)
        return {"name": name, **data}
    if "checkpoint" in data:
        msg = (
            f"model id {name!r} fixes its checkpoint ({entry.checkpoint}); for other weights name the family: "
            f"{{name: {entry.family}, checkpoint: ...}}"
        )
        raise RegistryError(msg)
    return {**entry.spec(), **data}


def identify(spec: Mapping[str, Any]) -> ModelId | None:
    """The registered id a family-form spec stands for, if any."""
    family = spec.get("name")
    matches = [
        entry
        for entry in model_ids().values()
        if entry.family == family and all(spec.get(k) == v for k, v in entry.spec().items() if k != "name")
    ]
    if not matches:
        return None
    best = max(len(m.config) for m in matches)
    top = [m for m in matches if len(m.config) == best]
    return top[0] if len(top) == 1 else None


def display_name(spec: Mapping[str, Any]) -> str:
    """A short name for logs and run records: the id when one matches, else ``<family>:<checkpoint basename>``."""
    entry = identify(spec)
    if entry is not None:
        return entry.name
    checkpoint = str(spec.get("checkpoint", ""))
    return f"{spec.get('name')}:{Path(checkpoint).name}" if checkpoint else str(spec.get("name"))


def same_tokenizer(old: Mapping[str, Any], new: Mapping[str, Any]) -> bool | None:
    """Whether two models tokenize text into the same ids."""
    tokenizer_options = {k: old.get(k) for k in TOKENIZER_OPTIONS} == {k: new.get(k) for k in TOKENIZER_OPTIONS}
    if old.get("checkpoint") is not None and old.get("checkpoint") == new.get("checkpoint") and tokenizer_options:
        return True
    if any(spec.get(k) is not None for spec in (old, new) for k in TOKENIZER_OPTIONS):
        return None
    facts = [entry.tokenizer if entry is not None else None for entry in (identify(old), identify(new))]
    if facts[0] is None or facts[1] is None:
        return None
    return facts[0] == facts[1]


__all__ = ["ModelId", "display_name", "identify", "resolve_model", "same_tokenizer"]
