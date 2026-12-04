"""Registries of pluggable components and the decorators that fill them."""

from __future__ import annotations

import importlib
import importlib.metadata
import logging
import pkgutil
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

_BUILTIN_PACKAGES = ("cobe.models", "cobe.cl", "cobe.transfer", "cobe.benchmarks")
_ENTRY_POINT_GROUP = "cobe.plugins"
_discovered = False


class RegistryError(KeyError):
    """Raised for unknown or duplicate component names."""


class Registry[C]:
    """A name -> class mapping for one kind of component."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, type[C]] = {}

    def register(self, name: str) -> Callable[[type[C]], type[C]]:
        """Return a class decorator registering the class under ``name``."""

        def decorator(cls: type[C]) -> type[C]:
            existing = self._items.get(name)
            if existing is not None and existing is not cls:
                msg = f"{self.kind} {name!r} already registered by {existing.__module__}.{existing.__qualname__}"
                raise RegistryError(msg)
            self._items[name] = cls
            cls.registry_name = name
            return cls

        return decorator

    def get(self, name: str) -> type[C]:
        """Return the class registered under ``name``."""
        discover()
        try:
            return self._items[name]
        except KeyError:
            known = ", ".join(sorted(self._items)) or "none"
            msg = f"unknown {self.kind} {name!r}; registered: {known}"
            raise RegistryError(msg) from None

    def names(self) -> list[str]:
        """Return the sorted registered names."""
        discover()
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        discover()
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())


def _import_tree(package: str) -> None:
    module = importlib.import_module(package)
    paths = getattr(module, "__path__", None)
    if paths is None:
        return
    for info in pkgutil.walk_packages(paths, prefix=f"{package}."):
        importlib.import_module(info.name)


def discover() -> None:
    """Import built-in component modules and plugin entry points once."""
    global _discovered
    if _discovered:
        return
    _discovered = True
    for package in _BUILTIN_PACKAGES:
        _import_tree(package)
    for entry in importlib.metadata.entry_points(group=_ENTRY_POINT_GROUP):
        logger.debug("loading plugin %s", entry.value)
        entry.load()


MLLMS: Registry[object] = Registry("mllm")
CL_METHODS: Registry[object] = Registry("cl_method")
TRANSFER_METHODS: Registry[object] = Registry("transfer_method")
BENCHMARKS: Registry[object] = Registry("benchmark")


@dataclass(frozen=True)
class ModelId:
    """A specific model: a registered family class plus the configuration values that pick its weights."""

    name: str
    checkpoint: str
    tokenizer: str | None = None
    title: str = ""
    config: Mapping[str, Any] = field(default_factory=dict, hash=False)
    family: str = ""

    def spec(self) -> dict[str, Any]:
        """The model spec the id stands for: ``{"name": family, "checkpoint": ..., **config}``."""
        return {"name": self.family, "checkpoint": self.checkpoint, **self.config}


_MODEL_IDS: dict[str, ModelId] = {}


def register_model_ids(family: str, ids: Iterable[ModelId]) -> None:
    """Register model ids of the family class ``family`` (what :func:`mllm`'s ``ids`` does)."""
    for item in ids:
        entry = replace(item, family=family)
        if {"name", "checkpoint"} & set(entry.config):
            msg = f"model id {entry.name!r}: 'name' and 'checkpoint' are not config defaults"
            raise RegistryError(msg)
        existing = _MODEL_IDS.get(entry.name)
        if existing is not None and existing != entry:
            msg = f"model id {entry.name!r} already registered for family {existing.family!r}"
            raise RegistryError(msg)
        if entry.name in MLLMS._items:
            msg = f"model id {entry.name!r} is also the name of a model family"
            raise RegistryError(msg)
        _MODEL_IDS[entry.name] = entry


def model_ids() -> dict[str, ModelId]:
    """Every registered model id (after discovery), by name."""
    discover()
    return dict(_MODEL_IDS)


def mllm(name: str, ids: Iterable[ModelId] = ()) -> Callable[[type[T]], type[T]]:
    """Register an MLLM family class under ``name``, with the model ids it runs."""
    register = MLLMS.register(name)
    declared = tuple(ids)

    def decorator(cls: type[T]) -> type[T]:
        if name in _MODEL_IDS:
            msg = f"model family {name!r} is also a model id"
            raise RegistryError(msg)
        register(cls)
        register_model_ids(name, declared)
        return cls

    return decorator


def cl_method(name: str) -> Callable[[type[T]], type[T]]:
    """Register a continual-learning method class under ``name``."""
    return CL_METHODS.register(name)


def transfer_method(name: str) -> Callable[[type[T]], type[T]]:
    """Register a transfer method class under ``name``."""
    return TRANSFER_METHODS.register(name)


def benchmark(name: str) -> Callable[[type[T]], type[T]]:
    """Register a benchmark class under ``name``."""
    return BENCHMARKS.register(name)
