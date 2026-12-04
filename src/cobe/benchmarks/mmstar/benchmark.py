"""MMStar, held out: one-pass multiple-choice accuracy with strict letter reading."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

from cobe.benchmarks.base import Scorer, ScoreResult
from cobe.benchmarks.scoring.choice import LETTERS, extract_choice
from cobe.benchmarks.scoring.heldout import TRAINING_BENCHMARKS, HeldoutBenchmark, clean_subset_name
from cobe.benchmarks.scoring.matching import align, meta_flags, meta_str, meta_str_map
from cobe.benchmarks.ucit.prism_format import clean_question
from cobe.data.rows import Prediction, Row, Turn
from cobe.registry import benchmark
from cobe.typing import JSON

QUESTIONS_FILE = "questions_all.json"
GT_FILE = "gt.json"


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


class MMStarScorer(Scorer):
    """MMStar accuracy (0-100) over one prediction per question."""

    version: ClassVar[str] = "1"

    def __init__(self, report_clean: bool = False) -> None:
        self.report_clean = report_clean

    def score(self, predictions: Sequence[Prediction], rows: Sequence[Row]) -> ScoreResult:
        """Score one prediction per row."""
        pairs = align(predictions, rows)
        correct: list[bool] = []
        unparsed = 0
        per_category: dict[str, list[bool]] = defaultdict(list)
        for row, pred in pairs:
            options = meta_str_map(row, "options") or dict.fromkeys(LETTERS, "")
            letter = extract_choice(pred.text, options)
            unparsed += letter is None
            ok = letter == row.answer
            correct.append(ok)
            per_category[meta_str(row, "category")].append(ok)
        details: dict[str, float] = {"unparsed_fraction": unparsed / len(pairs)}
        for name in sorted(per_category):
            details[f"category/{name}"] = 100.0 * sum(per_category[name]) / len(per_category[name])
        if self.report_clean:
            for bench in TRAINING_BENCHMARKS:
                keep = [
                    ok
                    for (row, _), ok in zip(pairs, correct, strict=True)
                    if not meta_flags(row, "overlaps").get(bench, True)
                ]
                if keep:
                    details[f"{clean_subset_name(bench)}/accuracy"] = 100.0 * sum(keep) / len(keep)
        return ScoreResult(
            value=100.0 * sum(correct) / len(correct), metric="accuracy", details=details, num_rows=len(pairs)
        )


@benchmark("mmstar")
class MMStar(HeldoutBenchmark):
    """MMStar (held out): ``mmstar/full``; clean subsets in its score's details (``clean-ucit/accuracy``, ...)."""

    title: ClassVar[str] = "MMStar"
    clean_metric: ClassVar[str] = "accuracy"

    def load_rows(self, task_id: str) -> Sequence[Row]:
        """Rows in the question file's order; uid = MMStar index, assistant turn = the answer letter."""
        root = self.root()
        questions = _read_json(root / QUESTIONS_FILE)
        gt = _read_json(root / GT_FILE)
        images = root.absolute()
        rows: list[Row] = []
        for record in questions:
            qid = str(record["question_id"])
            truth = gt[qid]
            meta: dict[str, JSON] = {
                "options": {str(k): str(v) for k, v in truth["options"].items()},
                "category": str(truth["category"]),
                "l2_category": str(truth["l2_category"]),
                "source": str(truth["source"]),
                "origin": [str(o) for o in truth["origin"]],
                "overlaps": {str(b): bool(v) for b, v in truth["overlaps"].items()},
            }
            rows.append(
                Row(
                    uid=qid,
                    task=task_id,
                    image=images / str(record["image"]) if record.get("image") else None,
                    turns=(Turn(clean_question(str(record["text"])), str(truth["answer"])),),
                    meta=meta,
                )
            )
        return rows

    def make_scorer(self) -> Scorer:
        """:class:`MMStarScorer` with the clean subsets."""
        return MMStarScorer(report_clean=True)
