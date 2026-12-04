"""Checking the old model's answers to the written questions."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from typing import Any

from cobe.transfer.cobe.writer import options_of


_LEADING_OPTION = re.compile(r"^([A-Z]|\d{1,2})(?:[.)]|\s|$)")


def check_answer(row: Mapping[str, Any], labels: Collection[str] | None) -> tuple[str, str | None, str | None]:
    """Validity of one answer."""
    answer = str(row["answer"]).strip()
    opts = options_of(row["question"])
    if opts:
        if answer in opts:
            return "choice", answer, None
        m = _LEADING_OPTION.match(answer)
        return ("choice", m.group(1), None) if m and m.group(1) in opts else ("choice", None, "not an option")
    if labels is not None:
        if answer in labels:
            return "choice", answer, None
        return "choice", None, "not a label"
    if row.get("truncated") or not row.get("closed", True):
        return "free", None, "cut at the token limit"
    return ("free", answer, None) if answer else ("free", None, "empty")


def collect_answers(
    answers: Iterable[Mapping[str, Any]], labels: Collection[str] | None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Check a task's answers; return the kept records and a summary."""
    rows = list(answers)
    kept: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    for r in rows:
        kind, answer, why = check_answer(r, labels)
        kinds[kind] += 1
        if answer is None:
            reasons[why or "?"] += 1
            continue
        kept.append(
            {
                "key": r["key"],
                "order": r["order"],
                "image": r["image"],
                "question": r["question"],
                "answer": answer,
                "conf": r["answer_logprob"],
                "kind": kind,
                "label": r.get("label"),
                "via": r.get("via"),
            }
        )
    summary = {
        "rows": len(rows),
        "kept": len(kept),
        "kinds": dict(kinds),
        "dropped": dict(reasons),
        "closed_set": labels is not None,
        "distinct_answers": len({k["answer"] for k in kept}),
    }
    return kept, summary
