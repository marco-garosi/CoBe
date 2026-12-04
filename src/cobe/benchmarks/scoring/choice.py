"""Multiple-choice scoring: read the chosen option letter strictly, without a judge model."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

LETTERS = "ABCD"

_ALONE = re.compile(r"^\s*[\(\[]?([A-Da-d])[\)\]]?\s*$")
_PUNCT = re.compile(r"^\s*[\(\[]?([A-Da-d])[\)\]\.:,]")
_SPACED = re.compile(r"^\s*([A-D])\s+(.+)$", re.DOTALL)
_STATED = re.compile(r"(?:answer\s*(?:is|:)?|option)\s*[\(\[]?([A-D])(?:[\)\]\.:,]|\s|$)", re.IGNORECASE)


def normalize_option(text: str) -> str:
    """Collapse whitespace, strip, drop a final period and lower-case (option-text comparison)."""
    return re.sub(r"\s+", " ", str(text)).strip().rstrip(".").lower()


def extract_choice(text: str, options: Mapping[str, str]) -> str | None:
    """Return the option letter a free-text answer chooses, or ``None``."""
    text = str(text or "")
    match = _ALONE.match(text) or _PUNCT.match(text)
    if match and match.group(1).upper() in options:
        return match.group(1).upper()
    match = _SPACED.match(text)
    if (
        match
        and match.group(1) in options
        and normalize_option(match.group(2)) == normalize_option(options[match.group(1)])
    ):
        return match.group(1)
    match = _STATED.search(text)
    if match and match.group(1) in options:
        return match.group(1)
    target = normalize_option(text)
    hits = [letter for letter, option in options.items() if normalize_option(option) == target]
    return hits[0] if len(hits) == 1 else None


def circular_accuracy(groups: Mapping[int, Sequence[bool]]) -> float:
    """CircularEval accuracy (0-100): a question counts only if every rotation of its options was answered right."""
    if not groups:
        msg = "no question groups to score"
        raise ValueError(msg)
    return 100.0 * sum(all(rows) for rows in groups.values()) / len(groups)
