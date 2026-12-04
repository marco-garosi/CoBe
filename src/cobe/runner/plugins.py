"""Extra modules to import so their components register (besides built-ins and ``cobe.plugins`` entry points)."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import sys
from collections.abc import Iterable
from pathlib import Path

logger = logging.getLogger(__name__)

PLUGINS_ENV = "COBE_PLUGINS"
_loaded: set[str] = set()


def plugin_list(extra: Iterable[str] = ()) -> list[str]:
    """Plugins named in ``COBE_PLUGINS`` followed by ``extra``, without duplicates."""
    items = [p.strip() for p in os.environ.get(PLUGINS_ENV, "").split(",") if p.strip()]
    items.extend(str(e) for e in extra)
    return list(dict.fromkeys(_normalise(item) for item in items))


def _is_file(plugin: str) -> bool:
    return plugin.endswith(".py") or os.sep in plugin


def _normalise(plugin: str) -> str:
    """File plugins as absolute paths (stage files then work from any working directory); modules unchanged."""
    return str(Path(plugin).expanduser().resolve()) if _is_file(plugin) else plugin


def _import_file(path: Path) -> None:
    name = f"cobe_plugin_{path.stem}"
    if name in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        msg = f"cannot import plugin file {path}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


def load_plugins(plugins: Iterable[str]) -> None:
    """Import each plugin once (module name, or path of a ``.py`` file)."""
    for plugin in plugins:
        if plugin in _loaded:
            continue
        if _is_file(plugin):
            _import_file(Path(plugin).expanduser().resolve())
        else:
            importlib.import_module(plugin)
        _loaded.add(plugin)
        logger.debug("loaded plugin %s", plugin)
