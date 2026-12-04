"""Pair predictions with the test rows they answer, and read typed values from row metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from cobe.data.rows import Prediction, Row


def align(predictions: Sequence[Prediction], rows: Sequence[Row]) -> list[tuple[Row, Prediction]]:
    """Return ``(row, prediction)`` pairs in the rows' order."""
    if not rows:
        msg = "no rows to score"
        raise ValueError(msg)
    by_uid: dict[str, Prediction] = {}
    for pred in predictions:
        if pred.uid in by_uid:
            msg = f"two predictions for row {pred.uid!r}"
            raise ValueError(msg)
        by_uid[pred.uid] = pred
    seen: set[str] = set()
    pairs: list[tuple[Row, Prediction]] = []
    missing: list[str] = []
    for row in rows:
        if row.uid in seen:
            msg = f"two rows with uid {row.uid!r} in {row.task!r}"
            raise ValueError(msg)
        seen.add(row.uid)
        found = by_uid.get(row.uid)
        if found is None:
            missing.append(row.uid)
        else:
            pairs.append((row, found))
    if missing:
        msg = f"{len(missing)} of {len(rows)} rows have no prediction, e.g. {missing[:3]}"
        raise ValueError(msg)
    extra = sorted(set(by_uid) - seen)
    if extra:
        msg = f"{len(extra)} predictions answer no given row, e.g. {extra[:3]}"
        raise ValueError(msg)
    return pairs


def meta_value(row: Row, key: str) -> object:
    """Return ``row.meta[key]``."""
    try:
        return row.meta[key]
    except KeyError:
        msg = f"row {row.uid!r} of {row.task!r} has no {key!r} in its metadata"
        raise KeyError(msg) from None


def meta_int(row: Row, key: str) -> int:
    """Return an integer metadata value."""
    value = meta_value(row, key)
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"row {row.uid!r}: meta[{key!r}] must be an int, got {value!r}"
        raise TypeError(msg)
    return value


def meta_str(row: Row, key: str) -> str:
    """Return a string metadata value."""
    value = meta_value(row, key)
    if not isinstance(value, str):
        msg = f"row {row.uid!r}: meta[{key!r}] must be a string, got {value!r}"
        raise TypeError(msg)
    return value


def meta_str_list(row: Row, key: str) -> list[str]:
    """Return a list-of-strings metadata value."""
    value = meta_value(row, key)
    if isinstance(value, str) or not isinstance(value, Sequence) or not all(isinstance(v, str) for v in value):
        msg = f"row {row.uid!r}: meta[{key!r}] must be a list of strings, got {value!r}"
        raise TypeError(msg)
    return [str(v) for v in value]


def meta_str_map(row: Row, key: str) -> dict[str, str]:
    """Return a string-to-string metadata mapping (e.g. option letter -> option text)."""
    value = meta_value(row, key)
    if not isinstance(value, Mapping) or not all(isinstance(v, str) for v in value.values()):
        msg = f"row {row.uid!r}: meta[{key!r}] must map strings to strings, got {value!r}"
        raise TypeError(msg)
    return {str(k): str(v) for k, v in value.items()}


def meta_flags(row: Row, key: str) -> dict[str, bool]:
    """Return a string-to-bool metadata mapping (e.g. training benchmark -> overlaps); empty if the key is absent."""
    value = row.meta.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping) or not all(isinstance(v, bool) for v in value.values()):
        msg = f"row {row.uid!r}: meta[{key!r}] must map strings to booleans, got {value!r}"
        raise TypeError(msg)
    return {str(k): bool(v) for k, v in value.items()}


def question_id(row: Row) -> str:
    """The source file's question id of a test row (``meta["question_id"]`` when the uid had to be made unique)."""
    value = row.meta.get("question_id")
    return row.uid if value is None else str(value)


def last_by_question_id(rows: Sequence[Row]) -> dict[str, Row]:
    """Question id -> the last row with that id."""
    return {question_id(row): row for row in rows}


def reference_rows(rows: Sequence[Row], legacy_question_id_lookup: bool = False) -> dict[str, Row]:
    """Uid -> the row whose reference a prediction for that uid is scored against."""
    if not legacy_question_id_lookup:
        return {row.uid: row for row in rows}
    last = last_by_question_id(rows)
    return {row.uid: last[question_id(row)] for row in rows}
