"""Which (state, task) cells of the accuracy matrix to evaluate, and which states a held-out ``at`` list names."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from cobe.experiment import Cells


@dataclass(frozen=True, slots=True)
class StateRow:
    """One row of the matrix."""

    label: str
    own: tuple[str, ...] = ()
    seen: tuple[str, ...] = ()

    @property
    def is_swap(self) -> bool:
        """True for the state right after a new model learned the old tasks."""
        return self.label.endswith(":swap")


def select_cells(
    states: Sequence[StateRow],
    tasks: Sequence[str],
    options: Iterable[Cells],
) -> list[tuple[str, str]]:
    """Return the union of the cells each option selects, in matrix order (states, then tasks)."""
    wanted: set[tuple[str, str]] = set()
    opts = set(options)
    columns = set(tasks)
    for index, state in enumerate(states):
        is_last = index == len(states) - 1
        if Cells.FULL in opts or (Cells.FINAL in opts and is_last):
            wanted.update((state.label, t) for t in tasks)
        if Cells.LOWER in opts:
            wanted.update((state.label, t) for t in state.seen if t in columns)
        if Cells.DIAGONAL in opts:
            wanted.update((state.label, t) for t in state.own if t in columns)
    return [(s.label, t) for s in states for t in tasks if (s.label, t) in wanted]


def resolve_at(
    at: Iterable[str],
    states: Sequence[StateRow],
    known: Mapping[str, object] | None = None,
) -> list[str]:
    """Expand a held-out ``at`` list into state labels."""
    labels = [s.label for s in states]
    addressable = set(known) if known is not None else set(labels)
    chosen: list[str] = []
    for item in at:
        if item == "every":
            chosen.extend(labels)
        elif item == "final":
            chosen.extend(labels[-1:])
        elif item == "swap":
            chosen.extend(s.label for s in states if s.is_swap)
        elif item in addressable:
            chosen.append(item)
        else:
            valid = ", ".join(["every", "final", "swap", *labels])
            msg = f"unknown state {item!r} in held-out 'at'; valid: {valid}"
            raise ValueError(msg)
    order = {label: i for i, label in enumerate(labels)}
    unique = list(dict.fromkeys(chosen))
    return sorted(unique, key=lambda label: order.get(label, len(order) + unique.index(label)))
