"""MMBench dev EN, held out: CircularEval accuracy with strict letter reading."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

from cobe.benchmarks.base import Scorer, ScoreResult
from cobe.benchmarks.scoring.choice import circular_accuracy, extract_choice
from cobe.benchmarks.scoring.heldout import TRAINING_BENCHMARKS, HeldoutBenchmark, clean_subset_name
from cobe.benchmarks.scoring.matching import align, meta_flags, meta_int, meta_str, meta_str_map
from cobe.benchmarks.ucit.prism_format import clean_question
from cobe.data.rows import Prediction, Row, Turn
from cobe.registry import benchmark
from cobe.typing import JSON

QUESTIONS_FILE = "mmbench_dev_en.json"
GT_FILE = "mmbench_dev_en_gt.json"
EXCLUDE_FILE = "mmbench_exclude.json"


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def mmbench_scores(rows: Sequence[Row], correct: Sequence[bool]) -> tuple[float, float | None]:
    """Circular and vanilla accuracy (0-100) of rows with known correctness."""
    groups: dict[int, list[bool]] = defaultdict(list)
    originals: list[bool] = []
    for row, ok in zip(rows, correct, strict=True):
        groups[meta_int(row, "group")].append(ok)
        if meta_int(row, "rotation") == 0:
            originals.append(ok)
    vanilla = 100.0 * (sum(originals) / len(originals)) if originals else None
    return circular_accuracy(groups), vanilla


class MMBenchScorer(Scorer):
    """MMBench CircularEval accuracy; option letters read with :func:`~cobe.benchmarks.scoring.choice.extract_choice`.
    """

    version: ClassVar[str] = "1"

    def __init__(self, report_clean: bool = False) -> None:
        self.report_clean = report_clean

    def score(self, predictions: Sequence[Prediction], rows: Sequence[Row]) -> ScoreResult:
        """Score one prediction per row."""
        pairs = align(predictions, rows)
        ordered = [row for row, _ in pairs]
        letters = [extract_choice(pred.text, meta_str_map(row, "options")) for row, pred in pairs]
        correct = [letter == row.answer for (row, _), letter in zip(pairs, letters, strict=True)]
        circular, vanilla = mmbench_scores(ordered, correct)
        details: dict[str, float] = {"unparsed_fraction": sum(x is None for x in letters) / len(letters)}
        if vanilla is not None:
            details["vanilla"] = vanilla
        by_group: dict[int, list[bool]] = defaultdict(list)
        group_l2: dict[int, str] = {}
        for row, ok in zip(ordered, correct, strict=True):
            group = meta_int(row, "group")
            by_group[group].append(ok)
            group_l2.setdefault(group, meta_str(row, "l2_category"))
        per_l2: dict[str, list[bool]] = defaultdict(list)
        for group, oks in by_group.items():
            per_l2[group_l2[group]].append(all(oks))
        for name in sorted(per_l2):
            details[f"l2/{name}"] = 100.0 * sum(per_l2[name]) / len(per_l2[name])
        if self.report_clean:
            for bench in TRAINING_BENCHMARKS:
                keep = [i for i, row in enumerate(ordered) if not meta_flags(row, "overlaps").get(bench, True)]
                if not keep:
                    continue
                c, v = mmbench_scores([ordered[i] for i in keep], [correct[i] for i in keep])
                details[f"{clean_subset_name(bench)}/circular"] = c
                if v is not None:
                    details[f"{clean_subset_name(bench)}/vanilla"] = v
        return ScoreResult(value=circular, metric="circular-accuracy", details=details, num_rows=len(pairs))


@benchmark("mmbench")
class MMBench(HeldoutBenchmark):
    """MMBench dev EN (held out): ``mmbench/full``; clean subsets in its score's details (``clean-ucit/circular``)."""

    title: ClassVar[str] = "MMBench"
    clean_metric: ClassVar[str] = "circular"

    def load_rows(self, task_id: str) -> Sequence[Row]:
        """Rows in the question file's order; uid = MMBench row index, assistant turn = the answer letter."""
        root = self.root()
        questions = _read_json(root / QUESTIONS_FILE)
        gt = _read_json(root / GT_FILE)
        exclude_path = root / EXCLUDE_FILE
        exclude: dict[str, set[int]] = {}
        if exclude_path.exists():
            exclude = {str(b): {int(g) for g in groups} for b, groups in _read_json(exclude_path).items()}
        images = root.absolute()
        rows: list[Row] = []
        for record in questions:
            qid = str(record["question_id"])
            truth = gt[qid]
            meta: dict[str, JSON] = {
                "options": {str(k): str(v) for k, v in truth["options"].items()},
                "group": int(truth["group"]),
                "rotation": int(truth["rotation"]),
                "n_options": int(truth["n_options"]),
                "category": str(truth["category"]),
                "l2_category": str(truth["l2_category"]),
            }
            if "source" in truth:
                meta["source"] = str(truth["source"])
            if exclude:
                meta["overlaps"] = {b: int(truth["group"]) in groups for b, groups in exclude.items()}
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
        """:class:`MMBenchScorer` with the clean subsets."""
        return MMBenchScorer(report_clean=True)
