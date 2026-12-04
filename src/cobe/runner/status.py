"""What a plan still needs, and diagnostics for outputs that exist under other keys."""

from __future__ import annotations


from collections.abc import Iterable

from cobe.runner.cache import Cache
from cobe.runner.stage import Stage


def required_keys(roots: Iterable[Stage], cache: Cache) -> set[str]:
    """Keys of the stages that must run for ``roots`` to be done."""
    needed: set[str] = set()
    seen: set[str] = set()
    stack = list(roots)
    while stack:
        stage = stack.pop()
        if stage.key in seen:
            continue
        seen.add(stage.key)
        if cache.is_done(stage):
            continue
        needed.add(stage.key)
        stack.extend(stage.inputs.values())
    return needed
