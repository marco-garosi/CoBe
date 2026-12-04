"""Exact-match accuracy, as PRISM scores UCIT's question-answer tasks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from cobe.benchmarks.base import Scorer, ScoreResult
from cobe.benchmarks.scoring.matching import align, reference_rows
from cobe.data.rows import Prediction, Row


def exact_match(prediction: str, reference: str) -> bool:
    """Return True if ``prediction`` equals ``reference`` ignoring case (``str.upper`` on both, no stripping)."""
    return prediction.upper() == reference.upper()


class ExactMatchScorer(Scorer):
    """Accuracy (0-100) of case-insensitive exact matches against each row's reference answer."""

    version: ClassVar[str] = "3"

    def __init__(self, legacy_question_id_lookup: bool = False) -> None:
        self.legacy_question_id_lookup = legacy_question_id_lookup

    def score(self, predictions: Sequence[Prediction], rows: Sequence[Row]) -> ScoreResult:
        """Score ``predictions`` against ``rows``."""
        pairs = align(predictions, rows)
        reference = reference_rows(rows, self.legacy_question_id_lookup)
        right = sum(exact_match(pred.text, reference[row.uid].answer) for row, pred in pairs)
        return ScoreResult(
            value=100.0 * right / len(pairs),
            metric="accuracy",
            details={"correct": float(right)},
            num_rows=len(pairs),
        )
